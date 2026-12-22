using Test
using GPUToolbox

@testset "StaticWait" begin
    @test cooperative_wait(StaticWait(identity), 42; spin=false) == Some(42)
    @test cooperative_wait(StaticWait(identity), nothing; spin=false) == Some(nothing)
    @test_throws ErrorException cooperative_wait(StaticWait(_ -> error("static error")), 1;
                                                spin=false)
    # Distinct request types must reuse the same bounded regular pool.
    for i in 1:40
        @test cooperative_wait(StaticWait(identity), Val(i); spin=false) == Some(Val(i))
    end
    @test length(GPUToolbox.static_wait_workers) <= GPUToolbox.MAX_WAIT_WORKERS
    @test isempty(GPUToolbox.static_overflow_wait_workers)

    # Repeatedly alternate pools; a static worker must never take a default request.
    for i in 1:20
        @test cooperative_wait(identity, i; spin=false) == Some(i)
        @test cooperative_wait(StaticWait(identity), i; spin=false) == Some(i)
    end

    # The wait owns both captured and argument references while a GC-safe driver blocks.
    function rooted_wait()
        owner, obj = Ref(0), Ref(7)
        refs = (WeakRef(owner), WeakRef(obj))
        f = StaticWait(x -> begin
            GC.gc()
            @gcsafe_ccall uv_sleep(2::Cuint)::Cvoid
            owner[] += x[]
        end)
        @test cooperative_wait(f, obj; spin=false) == Some(7)
        return refs
    end
    refs = rooted_wait()
    GC.gc()
    @test all(r -> r.value === nothing, refs)
    tasks = [Threads.@spawn cooperative_wait(StaticWait(identity), i; spin=false)
             for i in 1:100]
    @test fetch.(tasks) == Some.(1:100)

    # Cancellation and interrupts share the ordinary request ownership rules.
    if isdefined(Base, :CancellationTokenSource)
        for cancellable in (false, true)
            src = Base.CancellationTokenSource()
            op = Operation()
            t = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(src)) do
                @async cooperative_wait(StaticWait(blocking_wait), op; spin=false, cancellable)
            end
            try
                @test waiting(op)
                Base.cancel!(src)
                if cancellable
                    @test timedwait(() -> istaskdone(t), 30) === :ok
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
        end
    end
    for cancellable in (false, true)
        op = Operation()
        t = @async cooperative_wait(StaticWait(blocking_wait), op; spin=false, cancellable)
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
            GC.gc()
        finally
            complete!(op)
        end
        @test_throws TaskFailedException wait(t)
        @test t.exception isa InterruptException
    end
end

@testset "StaticWait fresh process" begin
    mktempdir() do dir
        # An implicit package directory avoids Pkg, resolution and registry access.
        symlink(pkgdir(GPUToolbox), joinpath(dir, "GPUToolbox"); dir_target=true)
        mkpath(joinpath(dir, "StaticWaitProbe", "src"))
        write(joinpath(dir, "StaticWaitProbe", "src", "StaticWaitProbe.jl"), """
        module StaticWaitProbe
        using GPUToolbox
        execute() = cooperative_wait(StaticWait(identity), 42; spin=false)
        const PRECOMPILED = execute()
        precompile(execute, ())
        end
        """)
        check = """
        empty!(LOAD_PATH)
        push!(LOAD_PATH, $(repr(dir)), "@stdlib")
        using StaticWaitProbe
        @assert StaticWaitProbe.PRECOMPILED == Some(42)
        GC.gc()
        @assert StaticWaitProbe.execute() == Some(42)
        """
        julia = joinpath(Sys.BINDIR, Base.julia_exename())
        for _ in 1:2
            @test success(Cmd([julia, "--startup-file=no", "-e", check]))
        end
    end
end
