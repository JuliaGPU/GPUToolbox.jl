export StaticWait

"""
    StaticWait(wait)

Use `cooperative_wait(StaticWait(wait), obj)` for blocking driver waits in applications
compiled with `juliac --trim=safe`. The existing polling, result, exception and
interruption options still apply.

Each request enters a typed C callback instead of invoking `wait` in the caller's world.
The callback sees methods available at C entry, which can include later redefinitions;
it does not preserve the caller's world. Define all needed methods before using this
opt-in and do not redefine them: the inferred result type must also remain valid.
Finalizer and precompilation waits still run directly on the calling thread.

Static waits share one separate process-wide worker pool, with the same regular worker
limit and overflow policy as ordinary waits. When all regular workers are busy, pollable
requests poll until a worker is available; unpollable requests may use overflow workers.
Ordinary waits retain their caller-world worker path. Completion notifications
(`subscribe`) do not need static workers.
"""
struct StaticWait{F}
    wait::F
end
(f::StaticWait)(obj) = f.wait(obj)

mutable struct StaticWaitRequest{W,O,R} <: AbstractWaitRequest{W,O,R}
    const call::Vector{Tuple{W,O}}
    const result::Vector{R}
    exception::Any
    callback::Ptr{Cvoid}
    const done::Signal
    submitted::Bool
    StaticWaitRequest{W,O,R}() where {W,O,R} =
        new(sizehint!(Tuple{W,O}[], 1), sizehint!(R[], 1), nothing, C_NULL, Signal(), false)
end

@inline wait_request_type(::Type{W}, ::Type{O}, ::Type{R}) where {W<:StaticWait,O,R} =
    StaticWaitRequest{W,O,R}

# Only reached after cooperative_wait's generating-output early return. Obtain the
# process-local entry point on acquisition, never as serialized/precompiled state.
@inline function prepare_request!(request::T) where {T<:StaticWaitRequest}
    request.callback = @cfunction(perform!, Cvoid, (Ref{T},))
    return
end

mutable struct StaticWaitWorker
    const work::Vector{UInt8}
    const overflow::Bool
    request::Union{Nothing,StaticWaitRequest}
    StaticWaitWorker(overflow) = new(zeros(UInt8, UV_SEM_SIZE), overflow, nothing)
end

const static_wait_workers = StaticWaitWorker[]
const static_overflow_wait_workers = StaticWaitWorker[]
const idle_static_wait_workers = StaticWaitWorker[]
const idle_static_overflow_wait_workers = StaticWaitWorker[]

idle_workers(w::StaticWaitWorker) =
    w.overflow ? idle_static_overflow_wait_workers : idle_static_wait_workers

function static_wait_worker_loop(data::Ptr{Cvoid})
    worker = unsafe_pointer_to_objref(data)::StaticWaitWorker
    ccall(:jl_gc_disable_finalizers_internal, Cvoid, ())
    while true
        @gcsafe_ccall uv_sem_wait(worker.work::Ptr{Cvoid})::Cvoid
        request = worker.request::StaticWaitRequest
        worker.request = nothing
        # Passing a managed object roots its callable and arguments throughout the C
        # entry, including a GC-safe blocking wait. perform! catches wait exceptions.
        ccall(request.callback, Cvoid, (Any,), request)
        @lock wait_worker_lock push!(idle_workers(worker), worker)
        signal!(request.done)
    end
end

# Called with wait_worker_lock held. The worker vector roots the C thread's payload.
function create_static_wait_worker(overflow::Bool)
    worker = StaticWaitWorker(overflow)
    workers = overflow ? static_overflow_wait_workers : static_wait_workers
    push!(workers, worker)
    initialized = started = false
    try
        err = ccall(:uv_sem_init, Cint, (Ptr{Cvoid}, Cuint), worker.work, 0)
        err == 0 || Base.uv_error("uv_sem_init", err)
        initialized = true
        tid = Ref{NTuple{32,UInt8}}(ntuple(_ -> 0x00, Val(32)))
        cb = @cfunction(static_wait_worker_loop, Cvoid, (Ptr{Cvoid},))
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

function submit!(request::StaticWaitRequest, pollable::Bool)
    uninterruptible() do
        worker = @lock wait_worker_lock begin
            if !isempty(idle_static_wait_workers)
                pop!(idle_static_wait_workers)
            elseif length(static_wait_workers) < MAX_WAIT_WORKERS
                create_static_wait_worker(false)
            elseif pollable
                nothing
            elseif !isempty(idle_static_overflow_wait_workers)
                pop!(idle_static_overflow_wait_workers)
            else
                create_static_wait_worker(true)
            end
        end
        worker === nothing && return false
        worker.request = request
        ccall(:uv_sem_post, Cvoid, (Ptr{Cvoid},), worker.work)
        request.submitted = true
        return true
    end
end
