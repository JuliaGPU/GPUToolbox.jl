# a minimal launch macro, which calls the function and returns the keyword arguments
macro test_launch(ex...)
    p = GPUToolbox.parse_launch_macro(ex; name="@test_launch")
    esc(quote
        let
            $(p.bindings)
            ($(p.callee)($(p.args...)), (; $(p.kwargs...)))
        end
    end)
end

@testset "parse_launch_macro" begin
    parse(ex...; kwargs...) = GPUToolbox.parse_launch_macro(ex; name="@test_launch", kwargs...)

    p = parse(:(launch = false), :threads, :(blocks = 2), :(config...), :(f(x, ys...)))
    @test p.callee == :f
    @test p.options == Dict(:launch => false)
    @test p.kwargs == [:(threads = threads), :(blocks = 2), :(config...)]
    x, ys = p.roots
    @test p.bindings.args == [:($x = x), :($ys = ys)]
    @test p.args == [x, :($ys...)]

    # options are only the listed ones, as written
    p = parse(:(launch = true), :(backend = b()), :(f()); options=(:backend,))
    @test p.options == Dict(:backend => :(b()))
    @test p.kwargs == [:(launch = true)]
    @test isempty(p.args) && isempty(p.roots) && isempty(p.bindings.args)

    @test_throws "should be a function call" parse(:(threads = 1), :x)
    @test_throws "expects a function call" parse()
    @test_throws "invalid keyword argument '1'" parse(1, :(f()))
    @test_throws "invalid keyword argument 'a.b = 1'" parse(:(a.b = 1), :(f()))
    @test_throws "'launch' to @test_launch is repeated" parse(:(launch = true), :(launch = false), :(f()))
    @test_throws "keyword arguments are written before the call" parse(:(f(x; y=1)))
    @test_throws "keyword arguments are written before the call" parse(:(f(x, y=1)))
    @test_throws "should be a function call" parse(Expr(:call))

    # the expansion evaluates each argument once, in order
    order = []
    config = (; b=2)
    result = @test_launch a=(push!(order, :a); 1) config... (push!(order, :f); tuple)(
        (push!(order, :x); 1), (push!(order, :ys); (2, 3))...)
    @test result == ((1, 2, 3), (; a=1, b=2))
    @test order == [:x, :ys, :f, :a]
end

@testset "partition_kwargs" begin
    nt = (; c=3, a=1, d=4, b=2)
    @test GPUToolbox.partition_kwargs(nt) === (nt,)
    @test GPUToolbox.partition_kwargs(nt, (:b, :a)) === ((; a=1, b=2), (; c=3, d=4))
    @test GPUToolbox.partition_kwargs(nt, (:a, :x), (:a, :c)) === ((; a=1), (; c=3), (; d=4, b=2))
    @test GPUToolbox.partition_kwargs(nt, ()) === ((;), nt)

    # type stable and allocation-free for NamedTuples and constant groups
    partition(nt) = GPUToolbox.partition_kwargs(nt, (:a,), (:b, :c))
    @inferred partition(nt)
    partition!(r, nt) = (r[] = partition(nt); nothing)
    r = Ref{typeof(partition(nt))}()
    partition!(r, nt)
    @test @allocated(partition!(r, nt)) == 0

    # other collections of keyword arguments and groups
    kw(; kwargs...) = kwargs
    @test GPUToolbox.partition_kwargs(kw(; a=1, b=2), [:b]) === ((; b=2), (; a=1))
    @test GPUToolbox.partition_kwargs(Dict(:a => 1, :b => 2), [:a]) == ((; a=1), (; b=2))
end
