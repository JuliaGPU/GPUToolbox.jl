@testset "@public" begin
    # names, including macro names, with and without a PUBLIC_NAMES registry
    mod = @eval module $(gensym())
        using GPUToolbox: @public
        const PUBLIC_NAMES = Symbol[]
        @public foo
        @public bar, @baz
        @public @qux
        foo() = 1
        bar() = 2
        macro baz() end
        macro qux() end
        unlisted() = 3
    end
    declared = [:foo, :bar, Symbol("@baz"), Symbol("@qux")]
    # Expanding a declaration for inspection should have no side effects.
    macroexpand(mod, :(@public unlisted))
    @test mod.PUBLIC_NAMES == (VERSION >= v"1.11.0-DEV.469" ? Symbol[] : declared)

    mod_plain = @eval module $(gensym())
        using GPUToolbox: @public
        @public foo, bar
        foo() = 1
        bar() = 2
    end
    @test !isdefined(mod_plain, :PUBLIC_NAMES)

    if VERSION >= v"1.11.0-DEV.469"
        for name in declared
            @test Base.ispublic(mod, name)
            @test !Base.isexported(mod, name)
        end
        @test !Base.ispublic(mod, :unlisted)
        @test Base.ispublic(mod_plain, :foo) && Base.ispublic(mod_plain, :bar)

        @test Base.ispublic(GPUToolbox, Symbol("@public"))
    end
    @test !Base.isexported(GPUToolbox, Symbol("@public"))

    @test_throws "expects names or macro names" macroexpand(@__MODULE__, :(GPUToolbox.@public @foo(x)))
    @test_throws "expects names or macro names" macroexpand(@__MODULE__, :(GPUToolbox.@public a.b))
    @test_throws "expects names or macro names" macroexpand(@__MODULE__, :(GPUToolbox.@public a, 1 + 1))
end
