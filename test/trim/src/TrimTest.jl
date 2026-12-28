# an application that uses the functionality of GPUToolbox that back-ends need at run time,
# compiled into a trimmed executable (`juliac --trim=safe`) on CI
module TrimTest

using GPUToolbox

mutable struct Operation
    @atomic done::Bool
end
isdone(op::Operation) = @atomic op.done

# waits performed by a worker thread
function finish(op::Operation)
    @atomic op.done = true
    return 42
end
fail(::Operation) = throw(DivideError())
function worker_waits()
    something(cooperative_wait(finish, Operation(false); isdone)) == 42 || return false
    something(cooperative_wait(finish, Operation(false); spin=false)) == 42 || return false
    return try
        cooperative_wait(fail, Operation(false))
        false
    catch err
        err isa DivideError
    end
end

# waits for a completion notification
function subscribe(op::Operation, payload::Ptr{Cvoid})
    @atomic op.done = true
    GPUToolbox.signal_completion(payload)
end
function notified_wait()
    op = Operation(false)
    return cooperative_wait(finish, op; subscribe) === nothing && isdone(op)
end

const LAZY = LazyInitialized{Int}()
# not inlined, as can happen in larger applications
lazy(n) = @noinline get!(() -> n, LAZY)
memoized(n) = @memoize begin n end::Int
memoized_index(i) = @memoize index=i begin 2i end::Int
memoized_key(k) = @memoize key=k::Int begin 3k end::Int
caches(n) = lazy(n) == n && memoized(n) == n && memoized_index(n) == 2n &&
            memoized_key(n) == 3n

# functions of different types in one list
function callbacks(n)
    total = Ref(0)
    list = [GPUToolbox.Callback(() -> total[] += n),
            GPUToolbox.Callback(() -> total[] += length("ab"))]
    foreach(callback -> callback(), list)
    return total[] == n + 2
end

# a callback that queues another one, for a function of another type
const QUEUE = GPUToolbox.Callback[]
@noinline queue(f::F, x) where {F} = (push!(QUEUE, GPUToolbox.Callback(() -> f(x))); nothing)
release(total) = queue(((x, n),) -> x[] += n, (total, 2))
function nested_callbacks()
    total = Ref(0)
    queue(release, total)
    while !isempty(QUEUE)
        pop!(QUEUE)()
    end
    return total[] == 2
end

function check(name::String, ok::Bool)
    println(Core.stdout, name, ok ? ": passed" : ": failed")
    return ok
end

function (@main)(args::Vector{String})
    ok = check("worker waits", worker_waits())
    ok &= check("notified wait", notified_wait())
    ok &= check("caches", caches(length(args) + 1))
    ok &= check("callbacks", callbacks(length(args) + 1))
    ok &= check("nested callbacks", nested_callbacks())
    return ok ? 0 : 1
end

end
