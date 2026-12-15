"""
    @public foo, bar, @baz

Declare names public without exporting them. Import the macro explicitly with
`using GPUToolbox: @public`.

On Julia 1.11 and later this expands to a `public` declaration. On Julia 1.10
it does nothing unless the calling module defines `const PUBLIC_NAMES = Symbol[]`
to collect the names for forwarding by another module.
"""
macro public(ex)
    args = Meta.isexpr(ex, :tuple) ? ex.args : (ex,)
    syms = map(args) do arg
        if arg isa Symbol
            arg
        elseif Meta.isexpr(arg, :macrocall, 2) && arg.args[1] isa Symbol
            arg.args[1]
        else
            throw(ArgumentError("@public expects names or macro names, got `$arg`"))
        end
    end

    if VERSION >= v"1.11.0-DEV.469"
        return esc(Expr(:public, syms...))
    elseif isdefined(__module__, :PUBLIC_NAMES) &&
           getfield(__module__, :PUBLIC_NAMES) isa Vector{Symbol}
        return :(append!($(esc(:PUBLIC_NAMES)), $(Tuple(syms))))
    end
    return nothing
end

@public @public
