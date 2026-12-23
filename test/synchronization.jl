# an operation that the test completes explicitly, polled with `isdone` and waited for with
# `blocking_wait`, which blocks GC-safely like a driver call would
mutable struct Operation
    @atomic done::Bool
    @atomic waited::Bool    # whether `blocking_wait` has been called
end
Operation() = Operation(false, false)
complete!(op::Operation) = (@atomic op.done = true; op)
complete_after!(op::Operation, secs) = (Timer(_ -> complete!(op), secs); op)
isdone(op::Operation) = @atomic op.done
function blocking_wait(op::Operation)
    @atomic op.waited = true
    while !isdone(op)
        @gcsafe_ccall uv_sleep(1::Cuint)::Cvoid
    end
    return :waited
end

# bits-type argument and result, both of which would be boxed by an untyped request
struct Deadline
    time::UInt64
end
Deadline(secs::Real) = Deadline(time_ns() + round(UInt64, secs * 1e9))
passed(d::Deadline) = time_ns() >= d.time
function sleep_until(d::Deadline)
    while !passed(d)
        @gcsafe_ccall uv_sleep(1::Cuint)::Cvoid
    end
    return d.time
end

# the same wait, like CUDA.jl's: on an immutable object containing references, returning a
# status code (whose boxes, unlike those of small integers, are not cached)
primitive type Status 32 end
const WAITED = reinterpret(Status, Int32(0))
const wait_context = Ref(0)
status_wait((op, _)) = (blocking_wait(op); WAITED)
status_isdone((op, _)) = isdone(op)

worker_wait(d::Deadline) = cooperative_wait(sleep_until, d; isdone=passed, spin=false)
# not inlined, so that the result is returned (as with CUDA.jl's `synchronize`)
@noinline tuple_wait(op::Operation) =
    cooperative_wait(status_wait, (op, wait_context); isdone=status_isdone, spin=false)

# create deadlines after compilation, so measurements include actual blocking waits
Base.@constprop :none function worker_wait_allocations(n)
    bytes = 0
    for _ in 1:n
        d = Deadline(1e-3)
        bytes += @allocated worker_wait(d)
    end
    return bytes
end

Base.@constprop :none function tuple_wait_allocations(op, n)
    bytes = 0
    for _ in 1:n
        bytes += @allocated something(tuple_wait(op), WAITED)::Status
    end
    return bytes
end

# calling `isdone` or `subscribe` allocates a scope on Julia 1.15, to shield them from task
# cancellation, but not more than that
@static if isdefined(Base, :CANCEL_TOKEN)
    function shield_allocations()
        shield() = Base.ScopedValues.with(() -> nothing, Base.CANCEL_TOKEN => nothing)
        shield()
        return @allocated shield()
    end
else
    shield_allocations() = 0
end

# a wait whose function, object and result are immutable but contain references
@noinline function pooled_wait_weakrefs()
    owner, obj = Ref(0), Ref(0)
    refs = (WeakRef(owner), WeakRef(obj))
    wait = ((o, _),) -> (owner[] += o[]; (owner, 1))
    @test cooperative_wait(wait, (obj, 1); spin=false) == Some((owner, 1))
    return refs
end

# redefined during a wait, to return something else
changing_wait(_) = :before

function short_waits()
    for _ in 1:10
        cooperative_wait(blocking_wait, complete_after!(Operation(), 0.001); isdone)
    end
end

# run `f` while waits that can be polled do not get a worker, as those are all busy
function with_busy_workers(f)
    ops = [Operation() for _ in 1:GPUToolbox.MAX_WAIT_WORKERS]
    waiters = map(ops) do op
        @async cooperative_wait(blocking_wait, op; isdone, spin=false)
    end
    try
        @test all(waiting, ops)
        f()
    finally
        foreach(complete!, ops)
    end
    foreach(wait, waiters)
end

# wait for a worker to be waiting on `op`. the task that submitted it then waits too, as long
# as it runs on the current thread (i.e., it was created with `@async`).
waiting(op) = timedwait(() -> @atomic(op.waited), 30) === :ok

# signal a completion after a delay, from a thread that is not managed by Julia (like a
# driver's callback thread)
struct DelayedSignal
    payload::Ptr{Cvoid}
    ms::Cuint
end
function delayed_signal(arg::Ptr{DelayedSignal})
    signal = unsafe_load(arg)
    Libc.free(arg)
    @gcsafe_ccall uv_sleep(signal.ms::Cuint)::Cvoid
    GPUToolbox.signal_completion(signal.payload)
    return
end
function signal_later(payload, ms)
    arg = convert(Ptr{DelayedSignal}, Libc.malloc(sizeof(DelayedSignal)))
    unsafe_store!(arg, DelayedSignal(payload, ms))
    tid = Ref{NTuple{32, UInt8}}(ntuple(_ -> 0x0, 32))
    cb = @cfunction(delayed_signal, Cvoid, (Ptr{DelayedSignal},))
    err = ccall(:uv_thread_create, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), tid, cb, arg)
    @test err == 0
    ccall(:uv_thread_detach, Cint, (Ptr{Cvoid},), tid)
    return
end

# run `f` on a thread that is not managed by Julia
mutable struct ForeignCall
    const f::Any
    @atomic done::Bool
    @atomic failed::Bool
end
const foreign_calls = ForeignCall[]     # keep them alive
function foreign_call(arg::Ptr{Cvoid})
    call = unsafe_pointer_to_objref(arg)::ForeignCall
    try
        call.f()
    catch
        @atomic call.failed = true
    end
    @atomic call.done = true
    return
end
function on_foreign_thread(f)
    call = ForeignCall(f, false, false)
    push!(foreign_calls, call)
    tid = Ref{NTuple{32, UInt8}}(ntuple(_ -> 0x0, 32))
    cb = @cfunction(foreign_call, Cvoid, (Ptr{Cvoid},))
    err = ccall(:uv_thread_create, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
                tid, cb, pointer_from_objref(call))
    @test err == 0
    ccall(:uv_thread_detach, Cint, (Ptr{Cvoid},), tid)
    return call
end

@testset "cooperative_wait" begin
    # completed operations are detected by polling
    @test cooperative_wait(blocking_wait, complete!(Operation()); isdone) === nothing

    # polling can be limited to busy-waiting for some time
    @test cooperative_wait(blocking_wait, complete!(Operation()); isdone, spin=1e-3) === nothing
    @test cooperative_wait(blocking_wait, complete_after!(Operation(), 0.1); isdone,
                           spin=1e-6) == Some(:waited)
    @test_throws ArgumentError cooperative_wait(blocking_wait, Operation(); spin=-1)

    # without allocating
    let op = complete!(Operation())
        fast_wait(op) = cooperative_wait(blocking_wait, op; isdone)
        fast_wait(op)
        @test @allocated(fast_wait(op)) <= shield_allocations()
    end

    # requests are reused, so that waiting on a worker does not allocate either, also
    # not to box the object or the result
    let op = complete!(Operation())
        worker_wait_allocations(4)
        tuple_wait_allocations(op, 4)
        # the scheduler can allocate when the thread goes idle, so take the best batch
        @test minimum(worker_wait_allocations(32) for _ in 1:5) == 0
        @test minimum(tuple_wait_allocations(op, 32) for _ in 1:5) == 0
        d = Deadline(1e-3)
        @test worker_wait(d) == Some(d.time)
        @test tuple_wait(op) === Some(WAITED)
    end

    # other tasks on this thread keep running while waiting on a worker
    for polled in (false, true)
        op = complete_after!(Operation(), 30)   # in case the thread is blocked
        t = @async cooperative_wait(blocking_wait, op; isdone=polled ? isdone : nothing,
                                    spin=false)
        try
            @test waiting(op)
            for _ in 1:100
                yield()
            end
            @test !isdone(op)
        finally
            complete!(op)
        end
        @test fetch(t) == Some(:waited)
    end

    # errors are rethrown
    @test_throws ErrorException("oops") cooperative_wait(_ -> error("oops"), nothing)
    @test_throws InterruptException cooperative_wait(_ -> throw(InterruptException()), nothing)
    @test_throws ErrorException("oops") cooperative_wait(blocking_wait, Operation();
                                                         isdone=_ -> error("oops"))

    # an interrupt after the worker signalled the request resumes waiting, which returns
    # immediately
    let T = GPUToolbox.WaitRequest{typeof(identity),Nothing,Nothing},
        request = GPUToolbox.acquire_request(T),
        attempts = 0
        request.submitted = true
        GPUToolbox.signal!(request.done)
        interrupted_wait = function ()
            GPUToolbox.wait_cooperatively(request, nothing, nothing, false)
            attempts += 1
            attempts == 1 && throw(InterruptException())
        end
        t = @async GPUToolbox.wait_uninterrupted(interrupted_wait, nothing)
        finished = timedwait(() -> istaskdone(t), 10) === :ok
        @test finished
        finished || GPUToolbox.signal!(request.done)
        @test_throws TaskFailedException wait(t)
        @test t.exception isa InterruptException
        @test attempts == 2
        GPUToolbox.release_request(request)
    end

    # reused requests do not carry over a previous result or exception
    let value = Ref{Any}(:success)
        maybe_fail = _ -> value[] === :success ? :waited : throw(value[])
        value[] = nothing
        @test_throws Nothing cooperative_wait(maybe_fail, nothing; spin=false)
        value[] = :success
        @test cooperative_wait(maybe_fail, nothing; spin=false) === Some(:waited)
        value[] = false
        @test_throws Bool cooperative_wait(maybe_fail, nothing; spin=false)
        value[] = :success
        @test cooperative_wait(maybe_fail, nothing; spin=false) === Some(:waited)
    end

    for value in (nothing, UInt64(0xf123456789abcdef), "result", Ref(1), (Ref(1), 2))
        @test something(cooperative_wait(identity, value; spin=false)) === value
    end

    # idle requests do not keep the function, the object or the result alive
    refs = pooled_wait_weakrefs()
    GC.gc()
    @test all(r -> r.value === nothing, refs)

    # functions defined after the workers were started can be used
    f = @eval _ -> :new_function
    @test cooperative_wait(f, nothing) == Some(:new_function)

    # the function is called in the latest world, so it can be redefined during the wait
    let redefinition = Ref{Any}(:after)
        function redefining_isdone(_)
            value, redefinition[] = redefinition[], nothing
            value === nothing || @eval changing_wait(_) = $(QuoteNode(value))
            return false
        end
        @test cooperative_wait(changing_wait, nothing; isdone=redefining_isdone) ==
              Some(:after)
        # but not to return something else than was inferred
        redefinition[] = "after"
        @test_throws TypeError cooperative_wait(changing_wait, nothing;
                                                isdone=redefining_isdone)
        # only affecting waits by callers that do not see the new definition
        @test Base.invokelatest(cooperative_wait, changing_wait, nothing) == Some("after")
    end

    # a long wait does not delay other ones, even with more waits than worker threads
    for polled in (false, true)
        long = Operation()
        waiter = Threads.@spawn cooperative_wait(blocking_wait, long;
                                                 isdone=polled ? isdone : nothing)
        shorts = Task[]
        try
            for _ in 1:8
                push!(shorts, Threads.@spawn short_waits())
            end
            @test timedwait(() -> all(istaskdone, shorts), 30) === :ok
            @test !istaskdone(waiter)
        finally
            complete!(long)
        end
        foreach(wait, shorts)
        @test fetch(waiter) == Some(:waited)
    end

    # objects that cannot be polled do not wait for a worker to become available, as the
    # busy ones may be waiting for something that depends on it. the workers used for
    # those are not used for objects that can be polled, so that those remain bounded.
    let ops = [Operation() for _ in 1:2*GPUToolbox.MAX_WAIT_WORKERS]
        waiters = map(ops) do op
            @async cooperative_wait(blocking_wait, op; isdone, spin=false)
        end
        n_waited() = count(op -> @atomic(op.waited), ops)
        nonpolled = nothing
        try
            @test timedwait(() -> n_waited() == GPUToolbox.MAX_WAIT_WORKERS, 30) === :ok

            nonpolled = Threads.@spawn cooperative_wait(blocking_wait, complete!(Operation()))
            @test timedwait(() -> istaskdone(nonpolled), 30) === :ok

            for _ in 1:100
                yield()
            end
            @test n_waited() == GPUToolbox.MAX_WAIT_WORKERS
        finally
            foreach(complete!, ops)
        end
        @test fetch(nonpolled) == Some(:waited)
        foreach(wait, waiters)
    end

    # finalizers do not run on worker threads, where they could block it
    let pools = Symbol[]
        @noinline function object_with_finalizer()
            obj = Ref(0)
            finalizer(_ -> push!(pools, Threads.threadpool()), obj)
            return
        end
        collect_on_worker(_) = (object_with_finalizer(); GC.gc(); :collected)
        @test cooperative_wait(collect_on_worker, nothing) == Some(:collected)
        GC.gc()
        @test timedwait(() -> (yield(); !isempty(pools)), 30) === :ok
        @test :foreign ∉ pools
    end

    # interrupted waits keep waiting until the operation completes, unless cancellable
    for polled in (false, true), cancellable in (false, true)
        op = Operation()
        t = @async cooperative_wait(blocking_wait, op; cancellable, spin=false,
                                    isdone=polled ? isdone : nothing)
        try
            @test waiting(op)
            schedule(t, InterruptException(); error=true)
            if cancellable
                @test timedwait(() -> istaskdone(t), 30) === :ok
                @test !isdone(op)
            else
                for _ in 1:100
                    yield()
                end
                @test !istaskdone(t)
            end
        finally
            complete!(op)
        end
        @test_throws TaskFailedException wait(t)
        @test t.exception isa InterruptException
    end

    # the same goes for interrupts while polling
    for cancellable in (false, true)
        op = Operation()
        interrupted = Ref(false)
        function interrupting_isdone(op)
            interrupted[] || (interrupted[] = true; throw(InterruptException()))
            return isdone(op)
        end
        t = @async cooperative_wait(blocking_wait, op; cancellable,
                                    isdone=interrupting_isdone)
        try
            if cancellable
                @test timedwait(() -> istaskdone(t), 30) === :ok
                @test !isdone(op)
            else
                @test waiting(op)
                @test !istaskdone(t)
            end
        finally
            complete!(op)
        end
        @test_throws TaskFailedException wait(t)
        @test t.exception isa InterruptException
    end

    # also when polling because all workers are busy
    with_busy_workers() do
        op = Operation()
        polls = Ref(0)
        function interrupting_isdone(op)
            polls[] += 1
            polls[] == 1 && throw(InterruptException())
            return isdone(op)
        end
        t = @async cooperative_wait(blocking_wait, op; spin=false,
                                    isdone=interrupting_isdone)
        try
            @test timedwait(() -> polls[] > 10, 30) === :ok
            @test !istaskdone(t)
        finally
            complete!(op)
        end
        @test_throws TaskFailedException wait(t)
        @test t.exception isa InterruptException
    end

    # and for interrupts while spinning on the lock of the request pool (see below for the
    # conditions under which SIGINT can be tested)
    if Sys.islinux() && Threads.threadid() == 1 && !isdefined(Base, :CANCEL_TOKEN) &&
       !(v"1.12-" <= VERSION < v"1.13-")
        Base.exit_on_sigint(false)
        acquiring = Threads.Atomic{Bool}(false)
        holder = nothing
        try
            holder = on_foreign_thread() do
                @lock GPUToolbox.request_pool_lock begin
                    while !acquiring[]
                        @gcsafe_ccall uv_sleep(1::Cuint)::Cvoid
                    end
                    # give the main thread time to start spinning on the lock
                    @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                    ccall(:kill, Cint, (Cint, Cint), getpid(), Base.SIGINT)
                    @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                end
            end
            @test timedwait(() -> islocked(GPUToolbox.request_pool_lock), 30) === :ok
            op = complete_after!(Operation(), 0.5)
            @test_throws InterruptException begin
                acquiring[] = true
                cooperative_wait(blocking_wait, op; spin=false)
            end
            @test isdone(op)
        finally
            acquiring[] = true
            @test timedwait(() -> @atomic(holder.done), 30) === :ok
            @test !@atomic(holder.failed)
            Base.exit_on_sigint(true)
        end
    end

    # the same goes for task cancellation
    if isdefined(Base, :CancellationTokenSource)
        src = Base.CancellationTokenSource()
        op = Operation()
        t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(src)) do
            @async cooperative_wait(blocking_wait, op)
        end
        try
            @test waiting(op)
            Base.cancel!(src)
            for _ in 1:100
                yield()
            end
            @test !istaskdone(t)
        finally
            complete!(op)
        end
        @test_throws TaskFailedException wait(t)

        # also when polling finds the operation to have completed
        src = Base.CancellationTokenSource()
        Base.cancel!(src)
        op = complete!(Operation())
        t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(src)) do
            @async cooperative_wait(blocking_wait, op; isdone)
        end
        @test_throws TaskFailedException wait(t)
        @test t.exception isa Base.CancellationRequest

        # and when `isdone` contains a cancellation point, both when polling before handing
        # the wait to a worker, and because all workers are busy
        for busy in (false, true), cancellable in (false, true)
            (busy ? with_busy_workers : (f -> f()))() do
                src = Base.CancellationTokenSource()
                op = Operation()
                polls = Ref(0)
                function cancelling_isdone(op)
                    polls[] += 1
                    polls[] == 1 && Base.cancel!(src)
                    Base.checkcancel(Base.CANCEL_TOKEN[])
                    return isdone(op)
                end
                t = Base.ScopedValues.with(Base.CANCEL_TOKEN =>
                                           Base.CancellationToken(src)) do
                    @async cooperative_wait(blocking_wait, op; cancellable, spin=!busy,
                                            isdone=cancelling_isdone)
                end
                try
                    if cancellable
                        @test timedwait(() -> istaskdone(t), 30) === :ok
                        @test polls[] == 1
                    else
                        @test timedwait(() -> polls[] > 10, 30) === :ok
                        @test !istaskdone(t)
                    end
                finally
                    complete!(op)
                end
                @test_throws TaskFailedException wait(t)
                @test t.exception isa Base.CancellationRequest
            end
        end

        # when polling because all workers are busy, `isdone` does not need to contain one
        with_busy_workers() do
            src = Base.CancellationTokenSource()
            op = Operation()
            t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(src)) do
                @async cooperative_wait(blocking_wait, op; isdone, spin=false,
                                        cancellable=true)
            end
            yield()
            Base.cancel!(src)
            try
                @test timedwait(() -> istaskdone(t), 30) === :ok
            finally
                complete!(op)
            end
            @test_throws TaskFailedException wait(t)
            @test t.exception isa Base.CancellationRequest
        end

        # and while waiting for the lock of the worker pool
        src = Base.CancellationTokenSource()
        op = Operation()
        t = @lock GPUToolbox.wait_worker_lock begin
            t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(src)) do
                @async cooperative_wait(blocking_wait, op)
            end
            @test timedwait(() -> !isempty(GPUToolbox.wait_worker_lock.cond_wait), 30;
                            pollint=0.001) === :ok
            Base.cancel!(src)
            t
        end
        try
            @test waiting(op)
            @test !istaskdone(t)
        finally
            complete!(op)
        end
        @test_throws TaskFailedException wait(t)
        @test t.exception isa Base.CancellationRequest
    end

    # completion notifications from the driver, instead of a worker
    let
        # the callback may be invoked before registration returns
        subscribed = Ref(0)
        immediate = function (op, payload)
            subscribed[] += 1
            GPUToolbox.signal_completion(payload)
        end
        @test cooperative_wait(blocking_wait, Operation(); subscribe=immediate) === nothing
        @test subscribed[] == 1

        # completions are reused, so that waiting for one does not allocate
        let op = Operation()
            notified_wait(op) = cooperative_wait(blocking_wait, op; subscribe=immediate)
            notified_wait(op)
            @test @allocated(notified_wait(op)) <= shield_allocations()
        end

        # or later, from another thread, while other tasks on this thread keep running
        ticks = Ref(0)
        ticker = @async while ticks[] >= 0
            ticks[] += 1
            sleep(0.001)
        end
        op = Operation()
        @test cooperative_wait(blocking_wait, op; subscribe=(_, p) -> signal_later(p, 100),
                               isdone, spin=false) === nothing
        @test !@atomic(op.waited)
        @test ticks[] > 0
        ticks[] = -1
        wait(ticker)

        # errors while registering are rethrown
        failing = (_, _) -> error("oops")
        @test_throws ErrorException("oops") cooperative_wait(blocking_wait, Operation();
                                                             subscribe=failing)

        # interrupted waits keep waiting until notified, unless cancellable, in which case
        # a later notification is harmless
        for cancellable in (false, true)
            notified = Base.Event()
            payload = Ref{Ptr{Cvoid}}(C_NULL)
            subscribe = (_, p) -> (payload[] = p; notify(notified))
            t = @async cooperative_wait(blocking_wait, Operation(); subscribe, cancellable)
            wait(notified)
            yield()
            schedule(t, InterruptException(); error=true)
            if cancellable
                @test timedwait(() -> istaskdone(t), 30) === :ok
                GC.gc()
                signal_later(payload[], 10)
                sleep(0.1)
            else
                for _ in 1:100
                    yield()
                end
                @test !istaskdone(t)
                signal_later(payload[], 10)
            end
            @test_throws TaskFailedException wait(t)
            @test t.exception isa InterruptException
        end

        # also when the interrupt arrives while registering, in which case it is deferred
        # until registration has finished. SIGINT is delivered to the main thread, crashes
        # Julia 1.12 when it does not exit, and is a cancellation on Julia 1.14+.
        if Sys.islinux() && Threads.threadid() == 1 && !isdefined(Base, :CANCEL_TOKEN) &&
           !(v"1.12-" <= VERSION < v"1.13-")
            registrations = Ref(0)
            subscribe = function (_, p)
                registrations[] += 1
                ccall(:kill, Cint, (Cint, Cint), getpid(), Base.SIGINT)
                @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                signal_later(p, 200)
            end
            Base.exit_on_sigint(false)
            try
                t0 = time()
                @test_throws InterruptException cooperative_wait(blocking_wait, Operation();
                                                                 subscribe)
                @test time() - t0 >= 0.3
                @test registrations[] == 1
            finally
                Base.exit_on_sigint(true)
            end
        end

        # the same goes for task cancellation, which does not apply to `subscribe` either
        if isdefined(Base, :CancellationTokenSource)
            # cancelled while registering
            src = Base.CancellationTokenSource()
            registered = Ref(false)
            subscribe = function (_, p)
                Base.cancel!(src)
                Base.checkcancel(Base.CANCEL_TOKEN[])
                registered[] = true
                GPUToolbox.signal_completion(p)
            end
            t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(src)) do
                @async cooperative_wait(blocking_wait, Operation(); subscribe)
            end
            @test_throws TaskFailedException wait(t)
            @test t.exception isa Base.CancellationRequest
            @test registered[]

            for cancellable in (false, true)
                src = Base.CancellationTokenSource()
                notified = Base.Event()
                payload = Ref{Ptr{Cvoid}}(C_NULL)
                subscribe = (_, p) -> (payload[] = p; notify(notified))
                token = Base.CancellationToken(src)
                t = Base.ScopedValues.with(Base.CANCEL_TOKEN => token) do
                    @async cooperative_wait(blocking_wait, Operation(); subscribe,
                                            cancellable)
                end
                wait(notified)
                Base.cancel!(src)
                if cancellable
                    @test timedwait(() -> istaskdone(t), 30) === :ok
                    GC.gc()
                    signal_later(payload[], 10)
                    sleep(0.1)
                else
                    for _ in 1:100
                        yield()
                    end
                    @test !istaskdone(t)
                    signal_later(payload[], 10)
                end
                @test_throws TaskFailedException wait(t)
            end
        end
    end

    # finalizers cannot switch tasks, so they wait on the calling thread
    ret = Ref{Any}()
    @noinline function finalized_object()
        obj = Ref(0)
        finalizer(obj) do _
            ret[] = cooperative_wait(blocking_wait, complete!(Operation()))
        end
        return
    end
    finalized_object()
    GC.gc(); GC.gc()
    @test isassigned(ret) && ret[] == Some(:waited)
end

@testset "completion lock" begin
    l = GPUToolbox.YieldingSpinLock()
    @test_throws ConcurrencyViolationError Base.assert_havelock(l)
    @lock l @test Base.assert_havelock(l) === nothing
    if isdefined(Threads, :AbstractSpinLock)
        # reuse Base's method, as adding one causes invalidations
        @test parentmodule(which(Base.assert_havelock, Tuple{typeof(l)})) === Base.Threads
    end

    # a task that is woken up while the notifying thread still holds the lock waits for it
    # to be released
    cond = Base.GenericCondition(GPUToolbox.YieldingSpinLock())
    signalled = Ref(false)
    waiter = @async @lock cond begin
        while !signalled[]
            wait(cond)
        end
        islocked(cond)
    end
    call = on_foreign_thread() do
        @lock cond begin
            signalled[] = true
            notify(cond)
            @gcsafe_ccall uv_sleep(10::Cuint)::Cvoid
        end
    end
    @test timedwait(() -> istaskdone(waiter), 30) === :ok
    @test fetch(waiter)
    @test timedwait(() -> @atomic(call.done), 30) === :ok
    @test !@atomic(call.failed)

    # an interrupt while the woken task waits for the lock is only thrown once it holds it,
    # so that it does not release the lock of the notifying thread (see above for the
    # conditions under which SIGINT can be tested)
    if Sys.islinux() && Threads.threadid() == 1 && !isdefined(Base, :CANCEL_TOKEN) &&
       !(v"1.12-" <= VERSION < v"1.13-")
        Base.exit_on_sigint(false)
        c = GPUToolbox.Completion()
        @atomic c.state = GPUToolbox.PENDING
        parked = Threads.Atomic{Bool}(false)
        notifier = nothing
        try
            notifier = on_foreign_thread() do
                while !parked[]
                    @gcsafe_ccall uv_sleep(1::Cuint)::Cvoid
                end
                @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                @lock c.cond begin
                    @atomic c.state = GPUToolbox.SIGNALLED
                    notify(c.cond)
                    @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                    ccall(:kill, Cint, (Cint, Cint), getpid(), Base.SIGINT)
                    @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                end
            end
            @test_throws InterruptException begin
                parked[] = true
                GPUToolbox.wait_completion(c, false)
            end
            @test !islocked(c.cond.lock)
        finally
            parked[] = true
            @test timedwait(() -> @atomic(notifier.done), 30) === :ok
            @test !@atomic(notifier.failed)
            Base.exit_on_sigint(true)
        end
    end

    # a driver thread waiting for the lock lets the garbage collector run
    c = GPUToolbox.Completion()
    @atomic c.state = GPUToolbox.PENDING
    GC.@preserve c begin
        lock(c.cond)
        signal_later(pointer_from_objref(c), 0)
        @gcsafe_ccall uv_sleep(10::Cuint)::Cvoid
        GC.gc()
        unlock(c.cond)
        @test timedwait(() -> (@atomic c.state) == GPUToolbox.RELEASED, 30) === :ok
    end

    # an interrupt while signalling on the main thread (e.g., when a driver calls back from
    # a call made there) is only thrown once the completion has been released (see above
    # for the conditions under which SIGINT can be tested)
    if Sys.islinux() && Threads.threadid() == 1 && !isdefined(Base, :CANCEL_TOKEN) &&
       !(v"1.12-" <= VERSION < v"1.13-")
        Base.exit_on_sigint(false)
        c = GPUToolbox.Completion()
        @atomic c.state = GPUToolbox.PENDING
        signalling = Threads.Atomic{Bool}(false)
        holder = nothing
        try
            holder = on_foreign_thread() do
                @lock c.cond begin
                    while !signalling[]
                        @gcsafe_ccall uv_sleep(1::Cuint)::Cvoid
                    end
                    # give the main thread time to start spinning on the lock
                    @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                    ccall(:kill, Cint, (Cint, Cint), getpid(), Base.SIGINT)
                    @gcsafe_ccall uv_sleep(100::Cuint)::Cvoid
                end
            end
            @test timedwait(() -> islocked(c.cond.lock), 30) === :ok
            GC.@preserve c @test_throws InterruptException begin
                signalling[] = true
                GPUToolbox.signal_completion(pointer_from_objref(c))
            end
            @test (@atomic c.state) == GPUToolbox.RELEASED
            @test !islocked(c.cond.lock)
        finally
            signalling[] = true
            @test timedwait(() -> @atomic(holder.done), 30) === :ok
            @test !@atomic(holder.failed)
            Base.exit_on_sigint(true)
        end
    end
end

# waking a task on another thread while holding a lock that never yields used to cost a
# scheduler time slice (milliseconds) when both threads had to share a CPU
Sys.islinux() && @testset "single CPU" begin
    script = """
    using GPUToolbox
    wait200(_) = (@gcsafe_ccall usleep(200::Cuint)::Cint; nothing)
    function median_ns(reps)
        t = map(_ -> (t0 = time_ns(); cooperative_wait(wait200, nothing); time_ns() - t0),
                1:reps)
        return sort(t)[cld(reps, 2)]
    end
    median_ns(10)
    print(median_ns(100))
    """
    cpu = ccall(:sched_getcpu, Cint, ())
    cmd = setcpuaffinity(`$(Base.julia_cmd()) --startup-file=no --threads=1
                          --project=$(Base.active_project()) -e $script`, [cpu + 1])
    @test parse(Int, read(cmd, String)) < 2_000_000
end

@testset "precompilation" begin
    # a package that precompiles code waiting on a worker shouldn't have to precompile what
    # the worker calls, too
    mktempdir() do dir
        probe_dir = joinpath(dir, "WaitProbe")
        mkpath(joinpath(probe_dir, "src"))
        write(joinpath(probe_dir, "Project.toml"), """
        name = "WaitProbe"
        uuid = "0c8b0f7e-5b0e-4c7c-9d55-3b1b8f0a1a11"
        version = "0.1.0"

        [deps]
        Pkg = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
        """)
        write(joinpath(probe_dir, "src", "WaitProbe.jl"), """
        module WaitProbe
        using GPUToolbox

        struct Deadline
            time::UInt64
        end
        function sleep_until(d::Deadline)
            while time_ns() < d.time
                @gcsafe_ccall uv_sleep(1::Cuint)::Cvoid
            end
            return d.time
        end
        wait_until(d::Deadline) = something(cooperative_wait(sleep_until, d))
        precompile(wait_until, (Deadline,))

        # while generating output, the wait is performed on the calling thread. (with other
        # types than the above, so that this doesn't compile what the test checks for)
        const PRECOMPILE_RESULT = something(cooperative_wait(identity, 42))
        const PRECOMPILE_ERROR = try
            cooperative_wait(_ -> error("wait failed"), nothing)
        catch err
            err
        end
        end
        """)

        julia = joinpath(Sys.BINDIR, Base.julia_exename())
        setup = """
        using Pkg
        Pkg.develop(PackageSpec(path=$(repr(pkgdir(GPUToolbox)))))
        using WaitProbe
        """
        run(Cmd([julia, "--startup-file=no", "--project=$probe_dir", "-e", setup]))

        check = """
        using WaitProbe
        println(WaitProbe.PRECOMPILE_RESULT, " ", WaitProbe.PRECOMPILE_ERROR.msg)
        WaitProbe.wait_until(WaitProbe.Deadline(time_ns() + 10_000_000))
        """
        trace = joinpath(dir, "trace.jl")
        out = read(Cmd([julia, "--startup-file=no", "--project=$probe_dir",
                        "--trace-compile=$trace", "-e", check]), String)
        @test out == "42 wait failed\n"
        @test !occursin("GPUToolbox.perform!", read(trace, String))
    end
end
