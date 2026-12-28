struct CallbackObject   # a callable that isn't a function
    calls::Vector{Any}
    value::Int
end
(obj::CallbackObject)() = push!(obj.calls, obj.value)

@testset "Callback" begin
    Callback = GPUToolbox.Callback

    # functions of different types, capturing different kinds of values
    calls = []
    mutable_value = Ref(1)
    callbacks = [Callback(() -> push!(calls, 1)),
                 Callback(() -> push!(calls, (2, "two"))),
                 Callback(() -> push!(calls, mutable_value)),
                 Callback(CallbackObject(calls, 4)),
                 Callback(Returns(5))]
    @test isconcretetype(eltype(callbacks))
    @test all(isvalid, callbacks)
    @test all(callback -> callback() === nothing, callbacks)
    @test calls[1:2] == [1, (2, "two")] && calls[3] === mutable_value && calls[4] == 4
    @test length(calls) == 4

    # callbacks can throw and switch tasks
    @test_throws "oops" Callback(() -> error("oops"))()
    yielded = Ref(false)
    Callback(() -> (wait(@async yield()); yielded[] = true))()
    @test yielded[]

    # what is captured is kept alive
    function capture()
        obj = Ref(42)
        return WeakRef(obj), Callback(() -> push!(calls, obj[]))
    end
    weak, callback = @noinline capture()
    GC.gc()
    @test weak.value !== nothing
    callback()
    @test last(calls) == 42

    # redefinitions are picked up
    mod = @eval module $(gensym())
        calls = []
        f() = push!(calls, :old)
    end
    callback = Callback(mod.f)
    callback()
    @eval mod f() = push!(calls, :new)
    callback()
    @test mod.calls == [:old, :new]

    # callbacks that create callbacks of ever larger types don't take forever to compile
    nested = []
    deeper(f) = push!(nested, Callback(() -> deeper(() -> f())))
    longer(xs) = push!(nested, Callback(() -> longer((xs..., 1))))
    deeper(() -> 1)
    longer(())
    count_up(::Val{N}) where {N} = push!(nested, Callback(() -> count_up(Val(N + 1))))
    count_up(Val(1))
    @test length(nested) == 3

    # callbacks can be created by finalizers
    created = Ref{Any}()
    finalize(finalizer(x -> (created[] = Callback(() -> push!(calls, x[]))), Ref(43)))
    created[]()
    @test last(calls) == 43
end

@testset "Callback in a package image" begin
    mktempdir() do dir
        pkg = joinpath(dir, "ImageCallback")
        mkpath(joinpath(pkg, "src"))
        write(joinpath(pkg, "Project.toml"), """
            name = "ImageCallback"
            uuid = "0f0a2c52-9a57-4a0c-9f0e-3f3b8d5e7c14"
            version = "0.1.0"
            [deps]
            GPUToolbox = "096a3bc2-3ced-46d0-87f4-dd12716f4bfc"
            """)
        write(joinpath(pkg, "src", "ImageCallback.jl"), """
            module ImageCallback
            using GPUToolbox: Callback
            const calls = Int[]
            add(i) = Callback(() -> push!(calls, i))
            const saved = add(1)
            const created = Ref{Callback}()
            __init__() = (created[] = add(2); nothing)
            end
            """)
        script = """
            push!(LOAD_PATH, $(repr(dir)))
            using ImageCallback: calls, saved, created
            isvalid(created[]) || error("invalid")
            created[]()
            isvalid(saved) && error("valid")
            msg = try saved(); "" catch err; sprint(showerror, err) end
            occursin("package image", msg) || error("message: \$msg")
            calls == [2] || error("calls: \$calls")
            """
        depot = join([dir; DEPOT_PATH], Sys.iswindows() ? ';' : ':')
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
        @test success(pipeline(addenv(cmd, "JULIA_DEPOT_PATH" => depot); stderr))
    end
end
