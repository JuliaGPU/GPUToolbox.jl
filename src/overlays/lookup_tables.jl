# Binding overlays for lookup tables that Base and the standard libraries keep in `Vector`s

Base.Experimental.@MethodTable(lookup_table_overrides)

"""
    GPUToolbox.Overlays.lookup_table_overrides

Method table with binding overlays (see [`@binding_overlay`](@ref)) that make the lookup
tables of Base and Random, which are global `Vector`s that device code can't read, constant
tuples in device code. That makes the methods that read them work on a device: `ndigits`,
which reads `Base.powers_of_ten`, and the Ziggurat samplers behind `randn` and `randexp`,
which read Random's `ki`, `wi`, `fi` (normal distribution) and `ke`, `we`, `fe`
(exponential distribution). A tuple compiles to a constant in the device code, which is
indexed at run time. The table only supplies the data: the back-end still has to support
what these methods do otherwise, e.g. provide a random number generator.

See [`GPUToolbox.Overlays`](@ref) for how to use this table.
"""
lookup_table_overrides

# (tables that a Julia version doesn't have, or keeps otherwise, are skipped)
for (mod, name) in ((Base, :powers_of_ten),
                    (Random, :ki), (Random, :wi), (Random, :fi),     # normal distribution
                    (Random, :ke), (Random, :we), (Random, :fe))     # exponential distribution
    isdefined(mod, name) && Base.binding_module(mod, name) === mod && isconst(mod, name) &&
        getglobal(mod, name) isa Vector || continue
    @eval @binding_overlay lookup_table_overrides $mod.$name = Tuple($mod.$name)
end

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :lookup_table_overrides))
end
