export cooperative_wait

# Cooperative waiting: waiting for a GPU should not block the calling thread, so that other
# tasks can run in the meantime. To keep short waits fast, the object is first polled, and
# only then is the blocking wait handed to a worker thread while the calling task yields.


## fast path: polling

# handing the wait to a worker costs a couple of µs, or more when the worker thread has gone
# to sleep, so first poll the object: busy-waiting at first, then yielding to other tasks.
#
# the budget is a number of iterations, so how long it lasts depends on the machine and on
# the load: ~60 µs on an idle system, but longer when other tasks run, or the OS deschedules
# us, while yielding. that is intentional: a time-based budget performed worse on a loaded
# system, where waking up a worker that has gone to sleep gets expensive.
const SPIN_BUSY_ITERATIONS = 32
const SPIN_ITERATIONS = 256

# for devices that execute on the host's CPU cores, polling for that long competes with the
# operation for those cores, so they only busy-wait for a limited time (in nanoseconds)
function spin_until(isdone::F, obj, budget::UInt64) where {F}
    isdone(obj) && return true
    t0 = time_ns()
    while time_ns() - t0 < budget
        ccall(:jl_cpu_pause, Cvoid, ())
        GC.safepoint()
        isdone(obj) && return true
    end
    return false
end

function spin_until(isdone::F, obj) where {F}
    isdone(obj) && return true
    for i in 1:SPIN_ITERATIONS
        if i <= SPIN_BUSY_ITERATIONS
            ccall(:jl_cpu_pause, Cvoid, ())
            GC.safepoint()
        else
            yield()
        end
        isdone(obj) && return true
    end
    return false
end


## signalling between threads

# a spin lock whose waiters give up their CPU when they have to wait for long. a thread that
# wakes up a task on another thread holds the lock of the condition while doing so, and the
# woken task immediately takes that lock again. if it runs on the same CPU, it preempts the
# waking thread, and with a spin lock that never yields (like the one inside Base's
# `Threads.Condition`) would spin until the OS switches back. that takes a scheduler time
# slice, i.e., milliseconds, when the process can only use one CPU, and hundreds of µs when
# all cores are busy (e.g., with PoCL executing the next kernel).
#
# on Julia 1.13+, this reuses Base's spin lock implementation, overriding only `lock`.
# defining methods like `islocked` or `Base.assert_havelock` (needed to wait on a
# condition) for a new lock type invalidates the code Base compiled for conditions with an
# unknown lock type, which then has to be recompiled at exit (in `temp_cleanup_atexit`).
@static if isdefined(Threads, :AbstractSpinLock)
    mutable struct YieldingSpinLock <: Threads.AbstractSpinLock
        @atomic owned::Int      # as expected by the `AbstractSpinLock` methods
        YieldingSpinLock() = new(0)
    end
else
    # mutable, as an immutable wrapper is boxed when it is live across `try` (in `locked`)
    mutable struct YieldingSpinLock <: Base.AbstractLock
        const lock::Threads.SpinLock
    end
    YieldingSpinLock() = YieldingSpinLock(Threads.SpinLock())
    Base.trylock(l::YieldingSpinLock) = trylock(l.lock)
    Base.unlock(l::YieldingSpinLock) = unlock(l.lock)
    Base.islocked(l::YieldingSpinLock) = islocked(l.lock)
    Base.assert_havelock(l::YieldingSpinLock) = Base.assert_havelock(l.lock)
end

const LOCK_SPIN_ITERATIONS = 100

# waiting for the lock hits safepoints, so that the garbage collector can run, where an
# interrupt can be thrown. `wait(::GenericCondition)` relocks in a `finally` block, after
# which the caller unlocks, so if that throws before acquiring the lock, the caller would
# release a lock another thread holds. instead, interrupts are deferred until the lock is
# acquired: this either returns or throws with the lock held. (acquire it with `locked`.)
# that is not done with `disable_sigint`, which allocates on Julia 1.15.
function Base.lock(l::YieldingSpinLock)
    trylock(l) && return
    ccall(:jl_sigatomic_begin, Cvoid, ())
    i = 0
    while !trylock(l)
        if i < LOCK_SPIN_ITERATIONS
            ccall(:jl_cpu_pause, Cvoid, ())
            i += 1
        else
            yield_cpu()
        end
        GC.safepoint()
    end
    ccall(:jl_sigatomic_end, Cvoid, ())
    return
end

# like `@lock`, but releasing the lock when acquiring it throws (see above)
@inline function locked(f::F, l::YieldingSpinLock) where {F}
    try
        lock(l)
    catch
        unlock(l)
        rethrow()
    end
    try
        return f()
    finally
        unlock(l)
    end
end

# waiting on Base's locks and conditions is a cancellation point, unless told otherwise. that
# is used here instead of `shielded` (see below), as entering a scope allocates.
@static if isdefined(Base, :CANCEL_TOKEN)
    lock_uncancellable(l::ReentrantLock) = lock(l; cancel=nothing)
    wait_condition(cond, cancellable::Bool) =
        cancellable ? Base.wait(cond) : Base.wait(cond; cancel=nothing)
else
    lock_uncancellable(l::ReentrantLock) = lock(l)
    wait_condition(cond, cancellable::Bool) = Base.wait(cond)
end

# let the OS run another thread on this CPU
@static if Sys.iswindows()
    yield_cpu() = ccall((:SwitchToThread, "kernel32"), stdcall, Cint, ())
else
    yield_cpu() = ccall(:sched_yield, Cint, ())
end

# a flag that wakes up the task waiting for it, like a `Base.Event`, but protected by a
# yielding spin lock (see above)
mutable struct Signal
    const cond::Base.GenericCondition{YieldingSpinLock}
    @atomic set::Bool

    Signal() = new(Base.GenericCondition(YieldingSpinLock()), false)
end

function signal!(s::Signal)
    locked(s.cond.lock) do
        @atomic s.set = true
        notify(s.cond)
    end
    return
end

function wait_signal(s::Signal, cancellable::Bool)
    locked(s.cond.lock) do
        while !(@atomic s.set)
            wait_condition(s.cond, cancellable)
        end
    end
    return
end

reset_signal(s::Signal) = (@atomic s.set = false; nothing)


## slow path: worker threads

# blocking waits are performed on a pool of foreign threads (which Julia adopts). each
# worker handles a single request at a time, so a long wait does not delay other ones. idle
# workers are reused last-in-first-out, so that the others can stay asleep.
#
# idle workers wait on a semaphore rather than in Julia's scheduler, which spins for a while
# before putting the thread to sleep. when the worker and the caller it just woke share a
# CPU (e.g., when the process can only use one), the caller would have to wait for that.
# the semaphore is posted without holding a lock, as a woken worker that preempts the poster
# could otherwise have to wait for it to be released (see `YieldingSpinLock` above).
#
# the number of workers is bounded, because drivers often spin while waiting, occupying a
# CPU core per worker. when all workers are busy, objects that can be polled are polled on
# the calling thread instead, until a worker becomes available. other objects cannot wait
# for one, as that could deadlock (e.g., when the busy workers wait for operations that only
# complete after this wait does), so they get an overflow worker. those are kept separately,
# and only serve such objects, so the number of workers polled objects can occupy (and that
# can spin at the same time) remains bounded.
#
# workers never run finalizers, which may block (e.g., freeing GPU memory can wait for the
# device to become idle). that would keep the worker from notifying its waiter, and could
# deadlock if what the finalizer waits for depends on that. finalizers that become pending
# on a worker thread (e.g., when it triggers a collection) run on another thread instead.

# requests are reused, so that waiting on a worker does not allocate. they are typed by the
# function, the object and the inferred result type, so that those are not boxed either.
#
# workers do not know the type of a request, so they perform it through a C function pointer
# that is specialized for that type. unlike a dynamic call, that is supported by `juliac
# --trim`. it does mean that `wait` runs in the latest world, and not in the caller's.
#
# the arguments and the result are kept in vectors, which store immutable values inline
# (unlike a `Union{Nothing,T}` field when `T` contains references), and are emptied when the
# request is released, so that idle requests do not keep the driver's objects alive.
#
# only the caller releases a request, once the worker has signalled it (its last access to
# the request), or when polling found the object to have completed before submitting it.
# requests of interrupted or cancelled waits are not reused.
mutable struct WaitRequest{W,O,R}
    const call::Vector{Tuple{W,O}}  # `(wait, obj)`, while in use
    const result::Vector{R}         # empty if `wait` threw
    exception::Any
    const perform::Ptr{Cvoid}       # `perform!` for this type of request
    const done::Signal
    submitted::Bool                 # whether a worker has been handed the request

    WaitRequest{W,O,R}(perform::Ptr{Cvoid}) where {W,O,R} =
        new(sizehint!(Tuple{W,O}[], 1), sizehint!(R[], 1), nothing, perform, Signal(),
            false)
end

function perform!(request::WaitRequest{W,O,R}) where {W,O,R}
    try
        wait, obj = request.call[1]
        # this fails when `wait` was redefined since the caller's world, for which `R` was
        # inferred, and returns something that is not an `R`
        push!(request.result, wait(obj)::R)
    catch err
        request.exception = err
    end
    return
end

WaitRequest{W,O,R}() where {W,O,R} =
    WaitRequest{W,O,R}(@cfunction(perform!, Cvoid, (Ref{WaitRequest{W,O,R}},)))

# perform a request on the calling thread. Julia 1.10 does not put functions that are only
# used by `@cfunction` in a package image, so call `perform!` here, while generating output,
# instead of having it compiled on the first wait handed to a worker. (a function
# of its own, as a `request` in `cooperative_wait` would be boxed, being captured there.)
function wait_here(wait::W, obj::O) where {W,O}
    request = WaitRequest{W,O,Base.promote_op(wait, O)}()
    push!(request.call, (wait, obj))
    perform!(request)
    isempty(request.result) && throw(request.exception)
    return Some(request.result[1])
end

# we don't know the size of `uv_sem_t` (a `sem_t` on Linux, a Mach `semaphore_t` on macOS,
# a `HANDLE` on Windows), so reserve enough space
const UV_SEM_SIZE = 64

mutable struct WaitWorker
    const work::Vector{UInt8}   # a `uv_sem_t`, posted when handing over a request
    const overflow::Bool
    request::Union{Nothing,WaitRequest}

    WaitWorker(overflow::Bool) = new(zeros(UInt8, UV_SEM_SIZE), overflow, nothing)
end

const MAX_WAIT_WORKERS = 4
# all workers, keeping them rooted
const wait_workers = WaitWorker[]
const overflow_wait_workers = WaitWorker[]
# idle workers
const idle_wait_workers = WaitWorker[]
const idle_overflow_wait_workers = WaitWorker[]
const wait_worker_lock = ReentrantLock()

# idle requests, by type. the values are untyped, as checking them against `Vector` (a
# `UnionAll`) is much slower than against the expected `Vector{T}`.
const request_pools = IdDict{DataType,Any}()
const request_pool_lock = Threads.SpinLock()

# how long to poll before checking again whether a worker has become available
const POLL_RETRY_NS = 100_000

function acquire_request(::Type{T}) where {T<:WaitRequest}
    @lock request_pool_lock begin
        pool = get(request_pools, T, nothing)
        pool isa Vector{T} && !isempty(pool) && return pop!(pool)
    end
    return T()
end

function release_request(request::T) where {T<:WaitRequest}
    empty!(request.call)
    empty!(request.result)
    request.exception = nothing
    request.submitted = false
    reset_signal(request.done)
    @lock request_pool_lock push!(get!(Vector{T}, request_pools, T)::Vector{T}, request)
    return
end

function wait_worker_loop(data::Ptr{Cvoid})
    worker = unsafe_pointer_to_objref(data)::WaitWorker
    # never run finalizers on this thread (see above). this is never undone, so that also
    # `GC.enable_finalizers()` when releasing a lock doesn't run them.
    ccall(:jl_gc_disable_finalizers_internal, Cvoid, ())
    while true
        @gcsafe_ccall uv_sem_wait(worker.work::Ptr{Cvoid})::Cvoid
        request = worker.request::WaitRequest
        worker.request = nothing

        ccall(request.perform, Cvoid, (Any,), request)

        # become available before waking the caller, so that it finds this worker when it
        # immediately waits again
        release_wait_worker(worker)
        signal!(request.done)
    end
end

idle_workers(worker::WaitWorker) =
    worker.overflow ? idle_overflow_wait_workers : idle_wait_workers

function release_wait_worker(worker::WaitWorker)
    @lock wait_worker_lock push!(idle_workers(worker), worker)
end

# needs to be called with `wait_worker_lock` held
function create_wait_worker(overflow::Bool)
    worker = WaitWorker(overflow)
    workers = overflow ? overflow_wait_workers : wait_workers
    push!(workers, worker)
    initialized = started = false
    try
        err = ccall(:uv_sem_init, Cint, (Ptr{Cvoid}, Cuint), worker.work, 0)
        err == 0 || Base.uv_error("uv_sem_init", err)
        initialized = true

        # we don't know what the size of uv_thread_t is, so reserve enough space
        tid = Ref{NTuple{32, UInt8}}(ntuple(i -> 0x00, Val(32)))

        cb = @cfunction(wait_worker_loop, Cvoid, (Ptr{Cvoid},))
        err = ccall(:uv_thread_create, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
                    tid, cb, pointer_from_objref(worker))
        err == 0 || Base.uv_error("uv_thread_create", err)
        started = true
        ccall(:uv_thread_detach, Cint, (Ptr{Cvoid},), tid)
    finally
        if !started
            pop!(workers)
            initialized && ccall(:uv_sem_destroy, Cvoid, (Ptr{Cvoid},), worker.work)
        end
    end
    return worker
end

# hand a request to a worker, returning whether one was available. that is always the case
# for objects that cannot be polled, which use an overflow worker when all others are busy.
function submit!(request::WaitRequest, pollable::Bool)
    # handing over the request must not be interrupted or cancelled halfway, or the worker
    # would be lost
    defer_interrupts() do
        lock_uncancellable(wait_worker_lock)
        worker = try
            if !isempty(idle_wait_workers)
                pop!(idle_wait_workers)
            elseif length(wait_workers) < MAX_WAIT_WORKERS
                create_wait_worker(false)
            elseif pollable
                nothing
            elseif !isempty(idle_overflow_wait_workers)
                pop!(idle_overflow_wait_workers)
            else
                create_wait_worker(true)
            end
        finally
            unlock(wait_worker_lock)
        end
        worker === nothing && return false
        # wake the worker after releasing the lock, which it takes when done
        worker.request = request
        ccall(:uv_sem_post, Cvoid, (Ptr{Cvoid},), worker.work)
        request.submitted = true
        return true
    end
end


## slow path: completion notifications

# some drivers can notify us when an operation completes, by calling back from a thread of
# their own. that avoids a worker thread, which matters for devices that execute on the
# host's CPU cores: waking a worker while the operation starts delays it considerably.
#
# the callback directly wakes the waiting task, like a worker does, instead of going through
# the event loop, which would add a thread hop (and depends on the thread running the event
# loop to be available). the calling thread is adopted by Julia, which is safe as long as
# driver calls that may be waiting on the callback are GC-safe.

# a condition protected by a spin lock, so that signalling from a driver thread never blocks
# it in Julia's scheduler (as a `ReentrantLock` could)
mutable struct Completion
    const cond::Base.GenericCondition{YieldingSpinLock}
    @atomic state::Int      # one of the constants below
    registered::Bool        # whether the current waiter has registered the callback

    Completion() = new(Base.GenericCondition(YieldingSpinLock()), RELEASED, false)
end
const PENDING = 0
const SIGNALLED = 1
const RELEASED = 2          # the callback does not access the completion (anymore)

# completions are reused, so that waiting for one does not allocate. a completion goes back
# to the pool when its waiter is done with it, but it may still be in use by the callback
# (e.g., when the wait was interrupted, or the callback has not returned yet), so it is only
# taken out again once released. until then, the pool keeps it alive.
const completion_pool = Completion[]
const completion_pool_lock = Threads.SpinLock()

function acquire_completion()
    @lock completion_pool_lock begin
        for i in length(completion_pool):-1:1
            c = completion_pool[i]
            if (@atomic :acquire c.state) == RELEASED
                completion_pool[i] = completion_pool[end]
                pop!(completion_pool)
                c.registered = false
                return c
            end
        end
    end
    return Completion()
end

release_completion(c::Completion) = @lock completion_pool_lock push!(completion_pool, c)

"""
    GPUToolbox.signal_completion(payload::Ptr{Cvoid})

Signal that the operation a `subscribe` function (see [`cooperative_wait`](@ref)) registered
a notification for has completed, waking up the waiting task. This can be called from a
thread that is not managed by Julia (e.g., one owned by the driver), where it does not
throw.

On Julia's main thread, where interrupts are delivered, an interrupt that arrives while
signalling is only thrown once the completion has been released. Driver calls made on that
thread that can call back synchronously should therefore be made with interrupts disabled
(see `disable_sigint`), as `cooperative_wait` does when calling `subscribe`.
"""
function signal_completion(payload::Ptr{Cvoid})
    c = unsafe_pointer_to_objref(payload)::Completion
    # an interrupt must not leave the completion signalled halfway, or the waiting task
    # would never be woken. (not with `disable_sigint`, which allocates on Julia 1.15, so
    # that finalizers could run before they are inhibited below.)
    ccall(:jl_sigatomic_begin, Cvoid, ())
    # releasing the lock runs pending finalizers. that should not happen here, as the driver
    # may be holding locks a finalizer needs, so defer them to a thread managed by Julia.
    # (debug builds of Julia do run them when finalizers are re-enabled below.)
    ccall(:jl_gc_disable_finalizers_internal, Cvoid, ())
    lock(c.cond)
    @atomic c.state = SIGNALLED
    notify(c.cond)
    unlock(c.cond)
    ccall(:jl_gc_enable_finalizers_internal, Cvoid, ())
    # this is the last access, after which the completion may be freed
    @atomic :release c.state = RELEASED
    ccall(:jl_sigatomic_end, Cvoid, ())
    return
end

# register a completion notification for `obj`, unless already done (when resuming an
# interrupted wait). this must not be interrupted, or we would not know whether the
# callback was registered.
function subscribe!(subscribe::F, obj, c::Completion) where {F}
    c.registered && return
    @atomic c.state = PENDING
    try
        # registration may invoke the callback immediately, which is fine
        GC.@preserve c subscribe(obj, pointer_from_objref(c))
    catch
        # the callback was not registered, so the completion can be reused
        @atomic c.state = RELEASED
        rethrow()
    end
    c.registered = true
    return
end

function wait_completion(c::Completion, cancellable::Bool)
    locked(c.cond.lock) do
        while (@atomic c.state) == PENDING
            wait_condition(c.cond, cancellable)
        end
    end
    return
end


## entry point

# returns whether `obj` completed while polling for a worker to become available. when
# resuming an interrupted wait, keeps waiting for the submitted request.
function wait_cooperatively(request::WaitRequest, obj, isdone::D, cancellable::Bool) where {D}
    if !request.submitted && !submit!(request, isdone !== nothing)
        poll = () -> poll_until_submitted(request, obj, isdone)
        (cancellable ? poll() : shielded(poll)) && return true
    end

    wait_signal(request.done, cancellable)
    return false
end

# all workers are busy: poll the object, periodically checking for a worker
function poll_until_submitted(request::WaitRequest, obj, isdone::D) where {D}
    while true
        t0 = time_ns()
        while time_ns() - t0 < POLL_RETRY_NS
            isdone(obj) && return true
            yield()
        end
        # unlike waiting, yielding is not a cancellation point (a no-op when shielded)
        check_cancelled()
        submit!(request, true) && return false
    end
end

# run `f` in a scope that task cancellation does not apply to. entering a scope allocates, so
# this is only used to call functions we were passed, which may contain any cancellation
# point. callers check afterwards whether the task was cancelled in the meantime.
@static if isdefined(Base, :CANCEL_TOKEN)
    shielded(f::F) where {F} = Base.ScopedValues.with(f, Base.CANCEL_TOKEN => nothing)
    check_cancelled() = Base.checkcancel(Base.CANCEL_TOKEN[])
else
    shielded(f) = f()
    check_cancelled() = nothing
end

# like `disable_sigint`, which on Julia 1.15 also enters a scope to shield `f` from
# cancellation, and thus allocates
function defer_interrupts(f::F) where {F}
    ccall(:jl_sigatomic_begin, Cvoid, ())
    ret = f()
    # when `f` throws, unwinding does this
    ccall(:jl_sigatomic_end, Cvoid, ())
    return ret
end

# run `f` without it being interrupted or cancelled
uninterruptible(f::F) where {F} = shielded(() -> defer_interrupts(f))

"""
    cooperative_wait(wait, obj; subscribe=nothing, isdone=nothing, spin=true,
                     cancellable=false)

Wait for `obj` to complete without blocking the calling thread, so that other tasks can run
on it in the meantime.

`wait(obj)` should perform a blocking wait for `obj`. By default, it is executed on a
separate thread, so it should block in a GC-safe manner (e.g., using
[`@gcsafe_ccall`](@ref)) and set up any thread-local state it relies on (e.g., the active
context). It then uses the latest method definitions, which can be newer than the ones the
caller sees. If `wait` was redefined and returns a value that does not match the type that
was inferred for the caller, a `TypeError` is thrown.

Alternatively, if the driver can notify completion by calling back, pass a function
`subscribe(obj, payload::Ptr{Cvoid})` that registers such a callback, which in turn calls
[`GPUToolbox.signal_completion(payload)`](@ref GPUToolbox.signal_completion). This avoids
involving a worker thread, which matters for devices that execute on the host's CPU cores,
where waking a worker delays the operation. `wait` is then only used where the calling
thread cannot switch tasks (see below). The callback:

- has to be called exactly once, also when the operation fails, and may be called before
  `subscribe` returns;
- must not be registered if `subscribe` throws;
- may be called from any thread, but must not let exceptions escape into the driver.

`signal_completion` does not run finalizers on the calling thread, except on debug builds
of Julia, so with those, drivers that hold locks while invoking callbacks may deadlock if a
finalizer calls into the driver. Don't use `subscribe` with such drivers there.

Registering the callback, and any other driver call that may wait for callbacks to finish,
should be GC-safe (e.g., using [`@gcsafe_ccall`](@ref)): a thread calling back into Julia
may have to wait for the garbage collector, which waits for all threads executing Julia
code. For example, with OpenCL:

```julia
function notify_completion(event::cl_event, status::Cint, payload::Ptr{Cvoid})
    GPUToolbox.signal_completion(payload)
    return
end
subscribe(event, payload) =
    clSetEventCallback(event, CL_COMPLETE,
                       @cfunction(notify_completion, Cvoid, (cl_event, Cint, Ptr{Cvoid})),
                       payload)
```

If the wait can be interrupted (see `cancellable`), the callback may be called after
`cooperative_wait` has returned, so it should not use anything else the caller may release
by then.

`isdone(obj)`, if given, should return whether `obj` has completed without blocking. It is
used to detect short operations without involving another thread, and to poll `obj` while
all worker threads are busy. Objects that cannot be polled get an additional thread
instead.

`spin` determines how `obj` is polled before waiting as described above. By default, it is
polled for a while, first busy-waiting and then yielding to other tasks. For devices that
execute on the host's CPU cores, that competes with the operation for those cores, so pass
a duration in seconds (e.g., `spin=10e-6`) to only busy-wait for at most that long. With
`spin=false`, `obj` is not polled at all.

Returns `Some(wait(obj))`, or `nothing` if `wait` was not called because polling or a
notification found `obj` to have completed. In that case, calling `wait(obj)` should not
block for long (it may have to wait for the notification callback to return), and may
still be needed, e.g., to synchronize memory or to check for errors. Errors thrown by
`wait`, `subscribe` or `isdone` are rethrown.

If the wait is interrupted (i.e., an `InterruptException` is thrown) or the task is
cancelled, the default is to keep waiting, and only throw once `obj` has completed: the
operation may be using memory that the caller would release when unwinding. Note that
`wait(obj)` may not have been called by then. Waits with `cancellable=true` throw
immediately, while the operation may still be executing.

In finalizers, where it is not possible to switch tasks, and while generating output (e.g.,
during precompilation), `wait(obj)` is called on the calling thread instead.
"""
function cooperative_wait(wait::W, obj::O; subscribe::S=nothing, isdone::D=nothing,
                          spin::Union{Bool,Real}=true,
                          cancellable::Bool=false) where {W,O,S,D}
    spin isa Bool || spin >= 0 || throw(ArgumentError("spin duration must be non-negative"))
    GC.in_finalizer() && return Some(wait(obj))
    generating_output() && return wait_here(wait, obj)

    # fast path: poll the object, without allocating the state needed for the slow path.
    # like the slow path (see `wait_uninterrupted`), polling is shielded from cancellation,
    # and an interrupt is only thrown once the operation has completed, unless cancellable.
    interrupt = nothing
    if isdone !== nothing && spin !== false
        poll = if spin === true
            () -> spin_until(isdone, obj)
        else
            budget = round(UInt64, spin * 1e9)
            () -> spin_until(isdone, obj, budget)
        end
        done = try
            cancellable ? poll() : shielded(poll)
        catch err
            (cancellable || !(err isa InterruptException)) && rethrow()
            interrupt = err
            false
        end
        if done
            cancellable || check_cancelled()
            return nothing
        end
    end

    # slow path: wait for a completion notification, or hand the wait to a worker thread
    if subscribe === nothing
        R = Base.promote_op(wait, O)
        # an interrupt while spinning on the pool's lock is deferred like above
        acquired = nothing
        while acquired === nothing
            try
                acquired = acquire_request(WaitRequest{W,O,R})
            catch err
                (cancellable || !(err isa InterruptException)) && rethrow()
                interrupt === nothing && (interrupt = err)
            end
        end
        request = acquired::WaitRequest{W,O,R}
        push!(request.call, (wait, obj))
        slow_wait = () -> wait_cooperatively(request, obj, isdone, cancellable)
        polled = cancellable ? slow_wait() : wait_uninterrupted(slow_wait, interrupt)
        exception = request.exception
        result = isempty(request.result) ? nothing : Some{R}(request.result[1])
        release_request(request)
        polled && return nothing
        result === nothing && throw(exception)
        return result
    else
        c = acquire_completion()
        try
            slow_wait = function ()
                uninterruptible(() -> subscribe!(subscribe, obj, c))
                wait_completion(c, cancellable)
            end
            cancellable ? slow_wait() : wait_uninterrupted(slow_wait, interrupt)
        finally
            # when unwinding (e.g., because of an interrupt), the callback may still use
            # the completion, which the pool keeps alive until then
            defer_interrupts(() -> release_completion(c))
        end
        return nothing
    end
end

# an interrupt can be delivered wherever we yield or hit a safepoint. keep waiting, resuming
# from where we were, and throw the first interrupt once done. `slow_wait` itself is not
# cancellable, so cancellation is only checked for afterwards.
function wait_uninterrupted(slow_wait::F, interrupt) where {F}
    first_interrupt = interrupt
    local ret
    while true
        try
            ret = slow_wait()
            break
        catch err
            err isa InterruptException || rethrow()
            first_interrupt === nothing && (first_interrupt = err)
        end
    end
    first_interrupt === nothing || throw(first_interrupt)
    check_cancelled()
    return ret
end
