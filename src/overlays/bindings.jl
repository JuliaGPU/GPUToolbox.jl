# Giving host bindings a device-side meaning

# The function whose overlay methods are the declarations of binding overlays. It has no
# methods of its own, and is not meant to be called.
function binding_overlay end

# A declaration is a method `binding_overlay(::Declaration{...})` in the table it is declared
# in, which gives it the properties of a method overlay: a world age, a place in the
# declaring package's image, and an insertion, replacement or deletion that compilers notice.
# The type parameters identify the table (so that lookups in one table don't depend on
# declarations in another) and the source binding, so declaring an overlay for a binding
# again replaces the method. The method returns a `Ref` with the value, one per expansion of
# the macro, so a declaration that Julia restores when the one that replaced it is deleted
# (1.12+) has its own value.
struct Declaration{TableModule, TableName, SourceModule, SourceName}
end

"""
    Overlays.@binding_overlay table Mod.name = value

Give the global binding `Mod.name` the constant `value` in code compiled with method table
`table`: where that code reads the binding by name, it reads `value` instead. This is to
bindings what `Base.Experimental.@overlay` is to methods, and lets Base's own methods work on
a device when they read a global that is of no use there:

```julia
struct MyDeviceIO <: IO end     # `stdout` is declared `::IO`

# Base's `print(xs...) = print(stdout, xs...)` now prints to the device's stream
@binding_overlay method_table Base.stdout = MyDeviceIO()

# Base's `ndigits` reads a `Vector`, which device code can't; a tuple compiles to a constant
@binding_overlay method_table Base.powers_of_ten = Tuple(Base.powers_of_ten)
```

!!! warning

    Binding overlays are experimental. Their semantics may change in a minor release.

`table` has to be a method table declared with `Base.Experimental.@MethodTable`, which is
identified by its module and name. `Mod.name` is the binding to replace, the *source*. It has
to be a binding that `Mod` owns (not one it imports), and one of:

- a global that isn't constant, like `Base.stdout`. Any name that refers to the global reads
  `value`: `stdout` in a module that uses Base, or `Base.stdout`. `value` has to be of the
  global's declared type, which the code that reads it relies on.
- a constant that holds an object that `===` compares by address (see
  [`has_identity`](@ref)): a mutable object, like a `Vector` or a `BigInt`, other than a
  type, module, string, symbol or `Core.SimpleVector`. Any name that is bound to that object
  reads `value`, also in another module, or under another name (`const T = Mod.name`). The
  type of `value` is free, so code that reads the constant has to work with both. Other
  constants (e.g., numbers, tuples, strings, types and functions) cannot be replaced:
  nothing distinguishes them from other constants with the same value.

`value` is evaluated when the declaration is, and has to be something that device code can
use as a constant. It is neither copied nor frozen, and does not follow later changes to the
source: a tuple made from a `Vector` keeps the elements the vector had then. Which reads it
applies to, on the other hand, is decided when code is compiled, by what the source is in
that world: if the constant `Mod.name` is later bound to another `Vector`, the overlay
applies to reads of that one, and no longer to names that are still bound to the old one.

A table has one overlay per source. Like a method definition, declaring one again replaces
it (e.g., when Revise revises it), whoever declares it and however the table and the source
are written, but not while a package is being precompiled; and deleting a declaration that
replaced another restores that one (Julia 1.12+). Evaluating one expansion of the macro
again with another value is an error: use `@eval` to expand it each time.

# Which reads

Only reads that name the binding in the code are replaced: `name`, `Mod.name` and
`getglobal(Mod, :name)`, where `Mod` is a name for a constant module (or such a read itself,
as in `A.B.name`) and `name` is a literal. These refer to the host binding:

- reads through a module that is a value: an argument, a non-constant global, or a module
  that a binding overlay provides, even when the compiler knows which module it is;
- `getfield(Mod, :name)`, and reads with a memory order (`getglobal(Mod, :name, :monotonic)`);
- stores, and `isdefined`;
- a value that reaches device code in another way, e.g., as an argument.

`Mod.name` is taken to mean what Base defines it as: a table with binding overlays shouldn't
overlay `getproperty` for modules. GPUCompiler applies binding overlays when the method
table view of a job is one it knows (an `OverlayMethodTable`, a `StackedMethodTable` or a
`MethodTableStack`), and leaves code that switches to the latest world (`:latestworld`, Julia
1.12+) alone.

# Tables and invalidation

Like method overlays, binding overlays are looked up in the tables that a compiler stacks,
and the first table that has one for a read provides it. A table must not have overlays for
two constants that hold the same object: compiling code with that table fails once it reads
a global or a constant that could be overlaid.

Declaring, replacing or deleting an overlay invalidates the device code that depends on it,
which is compiled again when it is next needed. The dependency is broad: a new declaration
invalidates all code in which a read could be overlaid by a declaration in that table. Some
changes aren't noticed:

- on Julia 1.10 and 1.11, code doesn't depend on bindings, so rebinding the source, or a
  name that refers to it, isn't noticed;
- on 1.12 and 1.13, neither is replacing a name that a module uses implicitly by an explicit
  import of another global, as for code that Julia compiles;
- device code that a package image holds isn't invalidated by a declaration that was loaded
  before the image, from a package the image doesn't depend on (as for method overlays,
  JuliaLang/julia#63959). On 1.11, it isn't invalidated by a declaration that is loaded
  after the image either (as for method overlays, whose edges don't survive in 1.11 images).
"""
macro binding_overlay(table, ex)
    Meta.isexpr(ex, :(=)) && Meta.isexpr(ex.args[1], :.) ||
        throw(ArgumentError("expected `@binding_overlay table Mod.name = value`"))
    (mod, name), value = ex.args[1].args, ex.args[2]
    slot = Ref{Any}()
    # The operands are evaluated for the signature, so that evaluating the method definition
    # declares the value, also when Revise evaluates only that. The method is then defined
    # in the table that was checked.
    sig = :($(GlobalRef(Overlays, :binding_overlay))(
                ::$declaration_type($slot, $(esc(table)), $(esc(mod)), $name, $(esc(value)))))
    method = Expr(:macrocall, GlobalRef(Base.Experimental, Symbol("@overlay")), __source__,
                  :($declaration_table($slot)),
                  Expr(:(=), sig, Expr(:block, __source__, QuoteNode(slot))))
    return Expr(:block, method, nothing)
end

declaration_table(slot::Base.RefValue{Any}) = slot[].table

# Check a declaration of an overlay for `source.name` in `table`, store it in `slot`, and
# return the type its method is for.
function declaration_type(slot::Base.RefValue{Any}, @nospecialize(table), source::Module,
                          name::Symbol, @nospecialize(value))
    # Anything else than a table of `@MethodTable` would make the declaration an ordinary
    # method, or put it where no compiler looks.
    table isa Core.MethodTable && isdefined(table.module, table.name) &&
        getglobal(table.module, table.name) === table &&
        !(isdefined(Core, :methodtable) && table === Core.methodtable) ||
        throw(ArgumentError("cannot declare a binding overlay in `$(table isa Core.MethodTable ? "$(table.module).$(table.name)" : typeof(table))`: expected a method table declared with `Base.Experimental.@MethodTable`"))
    isdefined(source, name) ||
        throw(ArgumentError("cannot overlay `$source.$name`: it is not defined"))
    owner = Base.binding_module(source, name)
    owner === source ||
        throw(ArgumentError("cannot overlay `$source.$name`: `$source` imports it from `$owner`"))
    if isconst(source, name)
        has_identity(getglobal(source, name)) ||
            throw(ArgumentError("cannot overlay `$source.$name`: only globals, and constants that hold an object that `===` compares by address, can be overlaid"))
    else
        T = Core.get_binding_type(source, name)
        value isa T ||
            throw(ArgumentError("cannot overlay `$source.$name::$T` with a value of type `$(typeof(value))`"))
    end
    # (the method of an expansion that is evaluated again has the same slot, and so may the
    #  declaration that it replaces)
    isassigned(slot) && slot[].value !== value &&
        throw(ArgumentError("cannot declare the binding overlay for `$source.$name` again with another value from the same expansion of `@binding_overlay`: expand it again, e.g., with `@eval`"))
    slot[] = (; table, value)
    return Declaration{table.module, table.name, source, name}
end

"""
    Overlays.binding_overlay_signature(mt::Core.MethodTable) -> Type

The signature of the methods in `mt` that declare binding overlays (see
[`@binding_overlay`](@ref)). A compiler finds the declarations in `mt` by looking up the
methods for this signature in `mt`, and passing them to
[`binding_overlay_declaration`](@ref). Declarations in other tables don't intersect it.

Compilers rely on this encoding to invalidate code, which future versions have to keep:
every declaration is a method in `mt` that matches this signature, so declaring one is a
method insertion, and declaring it again or deleting it replaces or deletes that method.

This, [`binding_overlay_declaration`](@ref) and [`has_identity`](@ref) are the interface
between GPUToolbox and compilers. Unlike the semantics of binding overlays, it is stable
across GPUToolbox 3.x.
"""
binding_overlay_signature(mt::Core.MethodTable) =
    Tuple{typeof(binding_overlay), Declaration{mt.module, mt.name}}

"""
    Overlays.binding_overlay_declaration(method::Method) -> (source::GlobalRef, value)

The binding overlay that `method`, a method found with [`binding_overlay_signature`](@ref),
declares: a read of the binding `source`, resolved in the world that code is compiled for,
reads `value`. The value of a method doesn't change. For other methods, the result is
undefined.

This is part of the interface between GPUToolbox and compilers, which is stable across
GPUToolbox 3.x (see [`binding_overlay_signature`](@ref)).
"""
function binding_overlay_declaration(method::Method)
    _, _, source_mod, source_name = method.sig.parameters[2].parameters
    slot = (Base.uncompressed_ast(method).code[end]::Core.ReturnNode).val.value
    return GlobalRef(source_mod, source_name), (slot::Base.RefValue{Any})[].value
end

"""
    Overlays.has_identity(x) -> Bool

Whether `x` is an object that `===` compares by address: a mutable value other than a type,
module, string, symbol or `Core.SimpleVector` (the latter three compare by content). Only
constants that hold such an object can be the source of a binding overlay (see
[`@binding_overlay`](@ref)), as compiled code depends on the value of a constant and not on
the binding it was read from.

This is part of the interface between GPUToolbox and compilers, which is stable across
GPUToolbox 3.x (see [`binding_overlay_signature`](@ref)).
"""
has_identity(@nospecialize(x)) =
    ismutable(x) && !(x isa Union{Type,Module,String,Symbol,Core.SimpleVector})

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, Symbol("@binding_overlay"), :binding_overlay_signature,
              :binding_overlay_declaration, :has_identity))
end
