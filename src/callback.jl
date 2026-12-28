# calling functions whose type is no longer known

@public Callback

run_callback(f::F) where {F} = (f(); nothing)

# inference also looks at the function that a `@cfunction` calls. when that creates another
# callback, like when releasing a resource queues the release of another one, it stops there,
# as that could go on forever. trimmed programs can't contain the resulting code, so allow it
# as long as the types involved are small. that keeps closures and tuples that grow with
# every callback from being inferred indefinitely.
allow_nested_callbacks(@nospecialize(method), @nospecialize(caller_method),
                       @nospecialize(sig), @nospecialize(caller_sig)) =
    remaining_size(sig, 33) > 0

# subtract the number of types that `T` consists of from `n`, stopping at 0
function remaining_size(@nospecialize(T), n::Int)
    n -= 1
    T isa DataType || return n
    for param in T.parameters
        n > 0 || break
        n = remaining_size(param, n)
    end
    return n
end

"""
    Callback(f)

A function without arguments, to be called later on as `callback()`, which returns
`nothing`. Its type doesn't depend on that of `f`, so different functions can be stored in
the same list or field without calling them dynamically, which programs compiled with
`juliac --trim` don't support. To call `f(x)`, use `Callback(() -> f(x))`.

This only helps if the type of `f`, including what it captures, is known where the
`Callback` is created. That can be done from a finalizer. The callback keeps `f` and
everything it captures alive.

The function runs in the latest world, like with `invokelatest`. On Julia 1.10 and 1.11,
redefining a function that did nothing but return a constant may not have an effect on
existing callbacks. Errors are thrown to the caller as usual.

Callbacks can't be saved in a package image, so create them at run time, e.g., in
`__init__`. Calling one that was loaded from an image throws an error, and `isvalid` returns
`false` for it.
"""
mutable struct Callback
    const f::Any
    # `run_callback(f)`, compiled for this type of function. pointers are cleared when saving
    # an object in a package image, but only in mutable objects. (not `const`, or precompiled
    # code could contain the old value)
    pointer::Ptr{Cvoid}

    Callback(f::F) where {F} = new(f, @cfunction(run_callback, Cvoid, (Ref{F},)))
end

Base.isvalid(callback::Callback) = callback.pointer != C_NULL

function (callback::Callback)()
    isvalid(callback) ||
        error("Cannot call a callback that was saved in a package image; create it at run time instead")
    # passing the object that `f` is stored in is what `Ref{F}` expects, for any `F`.
    # (no foreign code is involved, so `f` can throw and switch tasks)
    ccall(callback.pointer, Cvoid, (Any,), callback.f)
    return
end

for method in methods(Callback)
    method.recursion_relation = allow_nested_callbacks
end
