using Test
using GPUToolbox
using InteractiveUtils
using IOCapture

@testset "GPUToolbox.jl" begin
    @testset "SimpleVersion" begin
        # Construct
        sv1 = SimpleVersion(42)
        @test sv1.major == 42
        @test sv1.minor == 0

        sv2 = SimpleVersion(42, 5)
        @test sv2.major == 42
        @test sv2.minor == 5

        sv3 = SimpleVersion("41")
        @test sv3.major == 41
        @test sv3.minor == 0

        sv4 = SimpleVersion("41.6")
        @test sv4.major == 41
        @test sv4.minor == 6

        sv5 = sv"43"
        @test sv5.major == 43
        @test sv5.minor == 0

        sv6 = sv"43.7"
        @test sv6.major == 43
        @test sv6.minor == 7

        @test_throws "invalid SimpleVersion string" SimpleVersion("42.5.0")
        @test_throws "invalid SimpleVersion string" SimpleVersion("bsrg")
        @test_throws "invalid SimpleVersion string" eval(:(sv"42.5.0"))
        @test_throws "invalid SimpleVersion string" eval(:(sv"bsrg"))

        # Comparison
        @test   sv3 < sv1  # (a.major < b.major)
        @test !(sv1 < sv3) # (a.major > b.major)
        @test   sv1 < sv2  # (a.minor < b.minor)
        @test !(sv4 < sv3) # (a.minor > b.minor)
        @test !(sv1 < sv1) # Default
        @test !(sv2 > sv2) # Default
    end

    @testset "Literals" begin
        @test 1i8 === Int8(1)
        @test 1i16 === Int16(1)
        @test 1i32 === Int32(1)
        @test_throws InexactError 128i8

        @test 1u8 === UInt8(1)
        @test 1u16 === UInt16(1)
        @test 1u32 === UInt32(1)
        @test_throws InexactError 256u8
    end

    @testset "gcsafe_ccall" begin
        function gc_safe_ccall()
            # jl_rand is marked as JL_NOTSAFEPOINT
            @gcsafe_ccall jl_rand()::UInt64
        end

        # interpolated function pointers
        fptr = cglobal(:jl_rand)
        @test (@gcsafe_ccall $fptr()::UInt64) isa UInt64
        if !GPUToolbox.HAS_CCALL_GCSAFE
            # like `@ccall` on these Julia versions, the fallback checks the pointer
            @test_throws ArgumentError @gcsafe_ccall $(nothing)()::UInt64
        end

        let llvm = sprint(code_llvm, gc_safe_ccall, ())
            # check that the call works
            @test gc_safe_ccall() isa UInt64
            # v1.10 is hard to test since ccall are just raw runtime pointers
            if VERSION >= v"1.11"
                if !GPUToolbox.HAS_CCALL_GCSAFE
                    # check for the gc_safe store
                    @test occursin("jl_gc_safe_enter", llvm)
                    @test occursin("jl_gc_safe_leave", llvm)
                else
                    @test occursin("store atomic i8 2", llvm)
                end
            end
        end
    end

    @testset "@enum_without_prefix" begin
        mod = @eval module $(gensym())
            using GPUToolbox
            @enum MY_ENUM MY_ENUM_VALUE
            @enum_without_prefix MY_ENUM MY_
        end

        @test mod.ENUM_VALUE == mod.MY_ENUM_VALUE

        # test with visibility=:export
        mod_export = @eval module $(gensym())
            using GPUToolbox
            @enum MY_ENUM MY_ENUM_A MY_ENUM_B
            @enum_without_prefix visibility=:export MY_ENUM MY_ENUM_
        end
        @test mod_export.A == mod_export.MY_ENUM_A
        @test mod_export.B == mod_export.MY_ENUM_B
        exported = names(mod_export)
        @test :A in exported
        @test :B in exported

        # test with visibility=:public
        @static if VERSION >= v"1.11"
            mod_public = @eval module $(gensym())
                using GPUToolbox
                @enum MY_ENUM MY_ENUM_P MY_ENUM_Q
                @enum_without_prefix visibility=:public MY_ENUM MY_ENUM_
            end
            @test mod_public.P == mod_public.MY_ENUM_P
            @test mod_public.Q == mod_public.MY_ENUM_Q
            # public but not exported
            @test :P in names(mod_public)
            @test !Base.isexported(mod_public, :P)
        end
    end

    @testset "LazyInitialized" begin
        # Basic functionality
        lazy = LazyInitialized{Int}()
        @test get!(lazy) do
            42
        end == 42

        # Should return same value on subsequent calls
        @test get!(lazy) do
            error("Should not be called")
        end == 42

        nothing_count = Ref(0)
        lazy_nothing = LazyInitialized{Union{Nothing,Int}}()
        @test get!(lazy_nothing) do
            nothing_count[] += 1
            nothing
        end === nothing
        @test nothing_count[] == 1
        @test get!(lazy_nothing) do
            error("Should not be called")
        end === nothing
        @test nothing_count[] == 1

    end

    @testset "LazyInitialized concurrency" begin
        init_count = Threads.Atomic{Int}(0)
        lazy = LazyInitialized{NTuple{4,Int}}()

        function build_tuple()
            id = Threads.atomic_add!(init_count, 1) + 1
            yield()
            return ntuple(Returns(id), 4)
        end

        tasks = [Threads.@spawn get!(build_tuple, lazy) for _ in 1:128]
        results = fetch.(tasks)
        @test init_count[] == 1
        @test all(==((1, 1, 1, 1)), results)
    end

    # Methods that only forward a callable are not specialized on it by default. If such a
    # call isn't inlined, `juliac --trim` cannot resolve it.
    @testset "specialization on forwarded callables" begin
        function invoked_signatures(f, types)
            code, _ = only(code_typed(f, types))
            targets = [ex.args[1] for ex in code.code if Meta.isexpr(ex, :invoke)]
            # Julia 1.12+ may refer to a `CodeInstance` instead of a `MethodInstance`
            return [(t isa Core.MethodInstance ? t : t.def).specTypes for t in targets]
        end

        callable = () -> rand(Int)
        F = typeof(callable)

        call_get!(f, lazy) = @noinline get!(f, lazy)
        @test Tuple{typeof(get!),F,LazyInitialized{Int}} in
              invoked_signatures(call_get!, (F, LazyInitialized{Int}))

        call_shielded(f) = @noinline GPUToolbox.shielded(f)
        @test Tuple{typeof(GPUToolbox.shielded),F} in invoked_signatures(call_shielded, (F,))
    end

    @testset "@memoize" begin
        # Test basic memoization without key
        call_count = Ref(0)
        function test_basic_memo()
            @memoize begin
                call_count[] += 1
                42
            end::Int
        end

        @test test_basic_memo() == 42
        @test call_count[] == 1
        @test test_basic_memo() == 42
        @test call_count[] == 1  # Should not increment

        nothing_call_count = Ref(0)
        function test_no_key_nothing_memo()
            @memoize begin
                nothing_call_count[] += 1
                nothing
            end::Union{Nothing,Int}
        end

        @test test_no_key_nothing_memo() === nothing
        @test nothing_call_count[] == 1
        @test test_no_key_nothing_memo() === nothing
        @test nothing_call_count[] == 1

        # Test memoization with key (dictionary)
        dict_call_count = Ref(0)
        function test_dict_memo(x)
            @memoize key=x::Int begin
                dict_call_count[] += 1
                x * 2
            end::Int
        end

        @test test_dict_memo(5) == 10
        @test dict_call_count[] == 1
        @test test_dict_memo(5) == 10
        @test dict_call_count[] == 1  # Should not increment
        @test test_dict_memo(3) == 6
        @test dict_call_count[] == 2  # Should increment for new key

        dict_nothing_call_count = Ref(0)
        function test_dict_nothing_memo(x)
            @memoize key=x::Int begin
                dict_nothing_call_count[] += 1
                nothing
            end::Union{Nothing,Int}
        end

        @test test_dict_nothing_memo(5) === nothing
        @test dict_nothing_call_count[] == 1
        @test test_dict_nothing_memo(5) === nothing
        @test dict_nothing_call_count[] == 1
        @test test_dict_nothing_memo(3) === nothing
        @test dict_nothing_call_count[] == 2

        # Test memoization with index (auto-growing array)
        index_call_count = Ref(0)
        function test_index_memo(x)
            @memoize index=x begin
                index_call_count[] += 1
                x * 3
            end::Int
        end

        @test test_index_memo(1) == 3
        @test index_call_count[] == 1
        @test test_index_memo(1) == 3
        @test index_call_count[] == 1  # Should not increment
        @test test_index_memo(2) == 6
        @test index_call_count[] == 2  # Should increment for new index

        index_nothing_call_count = Ref(0)
        function test_index_nothing_memo(x)
            @memoize index=x begin
                index_nothing_call_count[] += 1
                nothing
            end::Union{Nothing,Int}
        end

        @test test_index_nothing_memo(1) === nothing
        @test index_nothing_call_count[] == 1
        @test test_index_nothing_memo(1) === nothing
        @test index_nothing_call_count[] == 1
        @test test_index_nothing_memo(2) === nothing
        @test index_nothing_call_count[] == 2

        # `index` may come from APIs that return smaller integer types.
        int32_index_call_count = Ref(0)
        function test_index_memo_int32_index(x)
            @memoize index=x begin
                int32_index_call_count[] += 1
                Int(x) * 4
            end::Int
        end

        @test test_index_memo_int32_index(Int32(1)) == 4
        @test int32_index_call_count[] == 1
        @test test_index_memo_int32_index(Int32(1)) == 4
        @test int32_index_call_count[] == 1

        grow_counts = zeros(Int, 12)
        function test_index_grow(x)
            @memoize index=x begin
                grow_counts[x] += 1
                x + 100
            end::Int
        end

        @test [test_index_grow(i) for i in 1:12] == collect(101:112)
        @test [test_index_grow(i) for i in 1:12] == collect(101:112)
        @test all(==(1), grow_counts)

        bad_index_call_count = Ref(0)
        function test_bad_index_memo(x)
            @memoize index=x begin
                bad_index_call_count[] += 1
                x
            end::Int
        end

        @test_throws BoundsError test_bad_index_memo(0)
        @test_throws BoundsError test_bad_index_memo(-1)
        @test bad_index_call_count[] == 0

        # The body must only be expanded once, or a nested `@memoize` gets multiple caches.
        # Cover each way to miss: no storage yet, beyond its end, and an empty slot.
        nested_call_count = Ref(0)
        function test_nested_memo(x)
            @memoize index=x begin
                @memoize begin
                    nested_call_count[] += 1
                    100
                end::Int
            end::Int
        end

        @test test_nested_memo(1) == 100
        @test test_nested_memo(4) == 100
        @test test_nested_memo(2) == 100
        @test nested_call_count[] == 1

        @test_throws ArgumentError macroexpand(
            @__MODULE__, :(@memoize x::Int begin x end::Int)
        )
        @test_throws ArgumentError macroexpand(
            @__MODULE__, :(@memoize maxlen=2 begin 1 end::Int)
        )
    end

    @testset "@memoize concurrency" begin
        no_key_count = Threads.Atomic{Int}(0)
        function memo_no_key_stress()
            @memoize begin
                Threads.atomic_add!(no_key_count, 1)
                yield()
                1234
            end::Int
        end

        tasks = [Threads.@spawn memo_no_key_stress() for _ in 1:128]
        @test all(==(1234), fetch.(tasks))
        @test no_key_count[] == 1

        dict_count = Threads.Atomic{Int}(0)
        function memo_dict_stress(x)
            @memoize key=x::Int begin
                Threads.atomic_add!(dict_count, 1)
                yield()
                x * 10
            end::Int
        end

        keys = [mod1(i, 16) for i in 1:256]
        tasks = [Threads.@spawn memo_dict_stress(key) for key in keys]
        @test fetch.(tasks) == keys .* 10
        @test dict_count[] == 16

        index_count = Threads.Atomic{Int}(0)
        function memo_index_stress(x)
            @memoize index=x begin
                Threads.atomic_add!(index_count, 1)
                yield()
                x * 20
            end::Int
        end

        tasks = [Threads.@spawn memo_index_stress(key) for key in keys]
        @test fetch.(tasks) == keys .* 20
        @test index_count[] == 16

        index_count_after_warmup = index_count[]
        tasks = [Threads.@spawn memo_index_stress(key) for key in keys]
        @test fetch.(tasks) == keys .* 20
        @test index_count[] == index_count_after_warmup

        grow_race_count = Threads.Atomic{Int}(0)
        function memo_index_grow_race(x)
            @memoize index=x begin
                Threads.atomic_add!(grow_race_count, 1)
                yield()
                x * 30
            end::Int
        end

        @test memo_index_grow_race(1) == 30
        @test grow_race_count[] == 1
        tasks = [Threads.@spawn memo_index_grow_race(64) for _ in 1:128]
        @test all(==(64 * 30), fetch.(tasks))
        @test grow_race_count[] == 2
    end

    @testset "Session-safe caches" begin
        mktempdir() do dir
            probe_dir = joinpath(dir, "MemoSessionProbe")
            src_dir = joinpath(probe_dir, "src")
            mkpath(src_dir)

            write(joinpath(probe_dir, "Project.toml"), """
            name = "MemoSessionProbe"
            uuid = "5c47f73b-ac9c-4df8-9db3-37f1345bcb51"
            version = "0.1.0"

            [deps]
            Pkg = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
            """)

            write(joinpath(src_dir, "MemoSessionProbe.jl"), """
            module MemoSessionProbe

            using GPUToolbox

            const PRECOMPILE = Ref((0, 0, 0, 0))
            const LAZY = LazyInitialized{Int}()

            lazy_pid() = get!(() -> Int(getpid()), LAZY)

            function memo_no_key_pid()
                @memoize begin
                    Int(getpid())
                end::Int
            end

            function memo_index_pid(key)
                @memoize index=key begin
                    Int(getpid())
                end::Int
            end

            function memo_dict_pid(key)
                @memoize key=key::Int begin
                    Int(getpid())
                end::Int
            end

            precompile_values() =
                (lazy_pid(), memo_no_key_pid(), memo_index_pid(1), memo_dict_pid(1))

            runtime_values() =
                (lazy_pid(), memo_no_key_pid(), memo_index_pid(1), memo_index_pid(4), memo_dict_pid(1))

            if ccall(:jl_generating_output, Cint, ()) != 0
                PRECOMPILE[] = precompile_values()
            end

            end
            """)

            julia = joinpath(Sys.BINDIR, Base.julia_exename())
            toolbox_path = pkgdir(GPUToolbox)
            setup = """
            using Pkg
            Pkg.develop(PackageSpec(path=$(repr(toolbox_path))))
            Pkg.instantiate()
            using MemoSessionProbe
            """
            run(Cmd([julia, "--startup-file=no", "--project=$probe_dir", "-e", setup]))

            check = """
            using MemoSessionProbe
            pre = MemoSessionProbe.PRECOMPILE[]
            vals = MemoSessionProbe.runtime_values()
            println("RESULT ", join((pre..., vals..., Int(getpid())), ","))
            """
            out = read(Cmd([julia, "--startup-file=no", "--project=$probe_dir", "-e", check]), String)
            line = only(filter(startswith("RESULT "), split(out, '\n')))
            nums = parse.(Int, split(chop(line; head=7, tail=0), ","))
            precompile_vals = nums[1:4]
            runtime_vals = nums[5:9]
            runtime_pid = nums[10]

            @test all(!=(0), precompile_vals)
            @test all(==(runtime_pid), runtime_vals)
            @test all(!=(runtime_pid), precompile_vals)
        end
    end

    @testset "@checked" begin
        # Test checked function generation
        check_called = Ref(false)
        check_result = Ref{Any}(nothing)

        check(f) = begin
            check_called[] = true
            result = f()
            check_result[] = result
            result == 0 ? nothing : error("Check failed with code $result")
        end

        @checked function test_checked_func(should_fail::Bool)
            should_fail ? 1 : 0
        end

        # Test successful case
        check_called[] = false
        @test test_checked_func(false) === nothing
        @test check_called[]
        @test check_result[] == 0

        # Test failure case
        check_called[] = false
        @test_throws "Check failed with code 1" test_checked_func(true)
        @test check_called[]
        @test check_result[] == 1

        # Test unchecked version
        @test unchecked_test_checked_func(false) == 0
        @test unchecked_test_checked_func(true) == 1
    end

    @testset "@debug_ccall" begin
        # Test that debug_ccall works and captures output
        c = IOCapture.capture() do
            @debug_ccall time(C_NULL::Ptr{Cvoid})::Cint
        end

        @test c.value isa Cint
        @test occursin("time(Ptr{Nothing}", c.output)
        @test occursin("=", c.output)
    end

    @testset "device_throw" begin
        Overlays = GPUToolbox.Overlays
        f() = GPUToolbox.Overlays.@device_throw ArgumentError("invalid argument")
        g() = GPUToolbox.Overlays.@device_throw OverflowError("overflow")
        @test_throws ArgumentError("invalid argument") f()
        @test_throws OverflowError("overflow") g()
        # `DomainError(msg)` would take the message as the offending value
        h() = GPUToolbox.Overlays.@device_throw DomainError("out of domain")
        @test_throws DomainError(nothing, "out of domain") h()

        # the type and message reach `device_throw` as constants, so that back-ends can
        # report them, and the fallback throws without converting the message at run time
        ex = macroexpand(@__MODULE__,
                         :(GPUToolbox.Overlays.@device_throw ArgumentError("invalid argument")))
        @test ex == Expr(:call, Overlays.device_throw, :ArgumentError,
                         Val(Symbol("invalid argument")))
        ci = only(code_lowered(Overlays.reason_string, (Val{Symbol("invalid argument")},)))
        @test ci.code == [Core.ReturnNode("invalid argument")]

        @test_throws "string literal" macroexpand(@__MODULE__,
            :(GPUToolbox.Overlays.@device_throw ArgumentError(msg)))
        @test_throws "string literal" macroexpand(@__MODULE__,
            :(GPUToolbox.Overlays.@device_throw "message"))
    end

    @testset "overlay audit" begin
        Overlays = GPUToolbox.Overlays
        # every override in the shared tables replaces a Base method, and they don't overlap
        @test isempty(Overlays.audit(Overlays.float64_overrides, Overlays.int128_overrides,
                                     Overlays.throw_overrides))

        @eval module AuditTest
            Base.Experimental.@MethodTable(high)
            Base.Experimental.@MethodTable(low)
            struct Radians end
            Base.Experimental.@overlay high Base.sin(x::Float32) = x
            Base.Experimental.@overlay high Base.cos(x::Float32) = x
            Base.Experimental.@overlay low Base.sin(x::Float32) = x
            Base.Experimental.@overlay low Base.cos(x::Real) = x
            Base.Experimental.@overlay low Base.Checked.throw_overflowerr_negation(op, x, y) = x
            Base.Experimental.@overlay low Base.sin(x::Radians) = x
        end
        issues = Overlays.audit(AuditTest.high, AuditTest.low)
        found(issue, sig) = any(i -> i.issue === issue && i.method.sig == sig, issues)
        @test found(:shadowed, Tuple{typeof(sin), Float32})
        @test found(:partly_shadowed, Tuple{typeof(cos), Real})
        @test found(:dead, Tuple{typeof(Base.Checked.throw_overflowerr_negation), Any, Any, Any})
        @test length(issues) == 3
    end

    @testset "device functions" begin
        @eval module DeviceFunctionTest
            using GPUToolbox
            Base.Experimental.@MethodTable(method_table)
            macro device_override(ex)
                esc(GPUToolbox.Overlays.device_override(__module__, :method_table, ex))
            end
            macro device_function(ex)
                esc(GPUToolbox.Overlays.device_function(__module__, :method_table, ex))
            end

            host(x::Int) = x + 1
            @device_override host(x::Int) = x + 1

            @device_function single(x::Int) = x + 1
            @device_function @inline function parametric(x::T) where {T}
                return x + one(T)
            end
            @device_function @generated generated(x) = :(x + 1)
            # the host method throws, whatever the arguments are called
            @device_function shadowing(error::Int) = error + 1
            @device_function begin
                "documented device function"
                documented(x::Int) = x + 1

                other(x::Int) = x + 1
            end
        end
        mod = DeviceFunctionTest
        table = mod.method_table
        overlay(f, args...) = Base._methods_by_ftype(Tuple{typeof(f), map(typeof, args)...},
                                                     table, -1, Base.get_world_counter())

        @test mod.host(1) == 2
        @test length(overlay(mod.host, 1)) == 1
        for f in (mod.single, mod.parametric, mod.generated, mod.shadowing, mod.documented,
                  mod.other)
            @test_throws "not intended for use on the CPU" f(1)
            matches = overlay(f, 1)
            @test length(matches) == 1
            # the overlay has the actual implementation (invoking it requires Julia 1.12)
            if VERSION >= v"1.12"
                @test invoke(f, only(matches).method, 1) == 2
            end
        end
        @test occursin("documented device function", string(@doc mod.documented))
    end

    @testset "binding overlays" begin
        @eval module BindingOverlayTest
            using GPUToolbox.Overlays: @binding_overlay
            Base.Experimental.@MethodTable(method_table)
            Base.Experimental.@MethodTable(other_table)

            module Host
                global io::IO = devnull
                global untyped = 1
                const table = [1, 2, 3]
                const number = 1
                const tuple = (1, 2, 3)
                const name = "name"
                const svec = Core.svec(1, 2)
                const big = BigInt(2)^100
                export table
            end
            using .Host

            struct DeviceIO <: IO end

            @binding_overlay method_table Host.io = DeviceIO()
            @binding_overlay method_table Host.untyped = :anything
            @binding_overlay method_table Host.table = Tuple(Host.table)
            @binding_overlay other_table Host.table = (4, 5, 6)
        end
        mod = BindingOverlayTest
        Overlays = GPUToolbox.Overlays
        sig(table) = Overlays.binding_overlay_signature(table)
        methods_in(table) = [m.method for m in Base._methods_by_ftype(sig(table), table, -1,
                                                                      Base.get_world_counter())]
        declared(table) = Dict(Overlays.binding_overlay_declaration(m) for m in methods_in(table))

        @test declared(mod.method_table) ==
              Dict(GlobalRef(mod.Host, :io) => mod.DeviceIO(),
                   GlobalRef(mod.Host, :untyped) => :anything,
                   GlobalRef(mod.Host, :table) => (1, 2, 3))
        @test declared(mod.other_table) == Dict(GlobalRef(mod.Host, :table) => (4, 5, 6))
        # the declarations of one table are not those of another
        @test typeintersect(sig(mod.method_table), sig(mod.other_table)) === Union{}
        # the function is only a place for these methods
        @test isempty(methods(Overlays.binding_overlay))
        # the declarations are no issue for a stack of tables
        @test isempty(Overlays.audit(mod.method_table, mod.other_table))

        # declaring an overlay again replaces it, however the table and the binding are
        # written
        @eval mod const alias = other_table
        @eval mod const H = Host
        @eval mod @binding_overlay alias H.table = (7, 8, 9)
        @test declared(mod.other_table) == Dict(GlobalRef(mod.Host, :table) => (7, 8, 9))
        if VERSION >= v"1.12-"
            # deleting it restores the declaration it replaced, with that one's value
            Base.delete_method(only(methods_in(mod.other_table)))
            @test declared(mod.other_table) == Dict(GlobalRef(mod.Host, :table) => (4, 5, 6))
        end
        # ... but evaluating one expansion again can't change the value
        @eval mod next_value = 1
        ex = macroexpand(mod, :(@binding_overlay other_table Host.untyped = next_value))
        Core.eval(mod, ex)
        Core.eval(mod, ex)
        @eval mod next_value = 2
        @test_throws "again with another value from the same expansion" Core.eval(mod, ex)
        @test declared(mod.other_table)[GlobalRef(mod.Host, :untyped)] == 1
        # the table is evaluated once, and the declaration is made in the one that is checked
        @eval mod switch = other_table
        @eval mod @binding_overlay switch Host.untyped = (global switch = nothing; 3)
        @test declared(mod.other_table)[GlobalRef(mod.Host, :untyped)] == 3
        @eval mod switch = other_table
        @eval mod @binding_overlay switch (global switch = nothing; Host).untyped = 4
        @test declared(mod.other_table)[GlobalRef(mod.Host, :untyped)] == 4
        @eval mod struct Selector end
        @eval mod Base.getproperty(::Selector, ::Symbol) =
            (global switch = (switch === nothing ? other_table : nothing))
        @eval mod const selector = Selector()
        @eval mod switch = nothing
        @eval mod @binding_overlay selector.table Host.untyped = 5
        @test declared(mod.other_table)[GlobalRef(mod.Host, :untyped)] == 5
        @test isempty(methods(Overlays.binding_overlay))
        # Revise may evaluate only the method definition of a declaration, which declares
        # the value too
        @eval mod Base.Experimental.@MethodTable(revise_table)
        ex = macroexpand(mod, :(@binding_overlay revise_table Host.untyped = 2))
        Core.eval(mod, only(filter(arg -> Meta.isexpr(arg, :(=)), ex.args)))
        @test declared(mod.revise_table) == Dict(GlobalRef(mod.Host, :untyped) => 2)

        # tables: one of `@MethodTable`
        for table in (:nothing, :(Base.Experimental), :(Host.table),
                      (isdefined(Core, :methodtable) ? (:(Core.methodtable),) : ())...)
            @test_throws "expected a method table declared with" @eval mod @binding_overlay $table Host.io = DeviceIO()
        end
        # sources: a binding its module owns, global or holding an object
        @test_throws "only globals, and constants that hold an object that `===` compares by address" @eval mod @binding_overlay method_table Host.number = 2
        @test_throws "only globals, and constants that hold an object that `===` compares by address" @eval mod @binding_overlay method_table Host.tuple = (4, 5, 6)
        @test_throws "only globals, and constants that hold an object that `===` compares by address" @eval mod @binding_overlay method_table Host.name = "other"
        @test_throws "only globals, and constants that hold an object that `===` compares by address" @eval mod @binding_overlay method_table Base.sin = cos
        @test_throws "only globals, and constants that hold an object that `===` compares by address" @eval mod @binding_overlay method_table Core.Int = Int32
        # (a simple vector compares by content)
        @test_throws "only globals, and constants that hold an object that `===` compares by address" @eval mod @binding_overlay method_table Host.svec = (1, 2)
        @test_throws "`$(mod).Host.undefined`: it is not defined" @eval mod @binding_overlay method_table Host.undefined = 1
        @test_throws "`$(mod)` imports it from `$(mod.Host)`" @eval mod @binding_overlay method_table BindingOverlayTest.table = (1,)
        @test_throws "`Main` imports it from `Base`" @eval mod @binding_overlay method_table Main.stdout = DeviceIO()
        # values: a global's declared type holds
        @test_throws "with a value of type `Int64`" @eval mod @binding_overlay method_table Host.io = 1
        @test_throws "expected `@binding_overlay table Mod.name = value`" @macroexpand GPUToolbox.Overlays.@binding_overlay table name = 1
        # ... and none of these declared anything, here or in Base's table
        @test length(declared(mod.method_table)) == 3
        @test isempty(methods(Overlays.binding_overlay))
        # a mutable object other than those qualifies, whatever it represents
        @eval mod @binding_overlay method_table Host.big = 0
        @test declared(mod.method_table)[GlobalRef(mod.Host, :big)] == 0

        @test Overlays.has_identity([1])
        @test Overlays.has_identity(Ref(1))
        @test !Overlays.has_identity((1, 2))
        @test !Overlays.has_identity("string")
        @test !Overlays.has_identity(:symbol)
        @test !Overlays.has_identity(Int)
        @test !Overlays.has_identity(Base)
        @test !Overlays.has_identity(sin)
        @test !Overlays.has_identity(Core.svec(1, 2))
        @test Overlays.has_identity(BigInt(1))
    end

    @testset "lookup tables" begin
        Overlays = GPUToolbox.Overlays
        table = Overlays.lookup_table_overrides
        matches = Base._methods_by_ftype(Overlays.binding_overlay_signature(table), table, -1,
                                         Base.get_world_counter())
        declared = Dict(Overlays.binding_overlay_declaration(m.method) for m in matches)
        @test length(declared) == 7
        for (source, value) in declared
            vector = getglobal(source.mod, source.name)
            @test vector isa Vector
            @test value == Tuple(vector)
        end
        @test GlobalRef(Base, :powers_of_ten) in keys(declared)
        @test isempty(Overlays.audit(table, Overlays.throw_overrides, Overlays.int128_overrides,
                                     Overlays.float64_overrides))
    end

    @testset "host leaks" begin
        @eval module HostLeakTest
            using GPUToolbox
            Base.Experimental.@MethodTable(method_table)
            macro device_function(ex)
                esc(GPUToolbox.Overlays.device_function(__module__, :method_table, ex))
            end

            # declarations of device-only functions, in the forms back-ends use
            extern() = ccall("extern julia.gpu.state_getter", llvmcall, Int, ())
            intrinsic() = ccall("llvm.nvvm.read.ptx.sreg.tid.x", llvmcall, Int32, ())
            declared() = Base.llvmcall(("""
                declare i64 @julia.opencl.random_keys()
                define i64 @entry() {
                    %r = call i64 @julia.opencl.random_keys()
                    ret i64 %r
                }""", "entry"), Int64, Tuple{})
            const IR = ("""
                declare i64 @julia.opencl.random_keys()
                define i64 @entry() {
                    %r = call i64 @julia.opencl.random_keys()
                    ret i64 %r
                }""", "entry")
            constant() = Base.llvmcall(IR, Int64, Tuple{})

            # through calls that aren't inlined, including to a less specific method
            @noinline callee(x::Int) = x + extern()
            caller() = callee(1)
            @noinline target(x) = extern()
            @noinline target(x::Int) = 0
            invoker() = invoke(target, Tuple{Any}, 1)
            # mutual recursion, which is searched starting from either method
            @noinline recursive_a(n::Int) = n > 0 ? recursive_b(n - 1) : extern()
            @noinline recursive_b(n::Int) = n > 0 ? recursive_a(n - 1) : 0

            # signatures that Julia compiles after splitting unions, or that are compileable
            union_split(x::Union{Int32,Int64}) = x isa Int32 ? Int(intrinsic()) : 0
            abstract_union(x::Union{Int,AbstractString}) = extern()
            typevar(x::T) where {T<:Union{Int32,Int64}} = extern()
            dependent(x::T, y::S) where {T<:Union{Int32,Int64}, S<:T} = extern()
            functional(f::Function) = extern()

            module Submodule
                import ..extern
                submodule() = extern()
            end

            # host code
            host_intrinsic(x::Int32) = ccall("llvm.ctpop.i32", llvmcall, Int32, (Int32,), x)
            host_ir(x::Int64) = Base.llvmcall("%r = add i64 %0, 1\nret i64 %r", Int64,
                                              Tuple{Int64}, x)
            # not compiled for the host: not compileable, generated, or a device function
            abstract(x) = extern()
            @generated generated() = :(extern())
            @device_function device() = extern()
        end
        mod = HostLeakTest
        leaks = Dict(l.method => l.symbol for l in GPUToolbox.Overlays.host_leaks(mod))
        state, tid, keys = "julia.gpu.state_getter", "llvm.nvvm.read.ptx.sreg.tid.x",
                           "julia.opencl.random_keys"
        expected = Dict(
            which(mod.extern, Tuple{}) => state,
            which(mod.intrinsic, Tuple{}) => tid,
            which(mod.declared, Tuple{}) => keys,
            which(mod.constant, Tuple{}) => keys,
            which(mod.callee, Tuple{Int}) => state,
            which(mod.caller, Tuple{}) => state,
            which(mod.invoker, Tuple{}) => state,
            which(mod.recursive_a, Tuple{Int}) => state,
            which(mod.recursive_b, Tuple{Int}) => state,
            which(mod.union_split, Tuple{Int32}) => tid,
            which(mod.abstract_union, Tuple{Int}) => state,
            which(mod.typevar, Tuple{Int32}) => state,
            which(mod.dependent, Tuple{Int32, Int32}) => state,
            which(mod.functional, Tuple{Function}) => state,
            which(mod.Submodule.submodule, Tuple{}) => state)
        # Julia 1.10 and 1.11 only find methods of functions bound in the module, which
        # includes these
        @test leaks == expected
    end

    # the throw overrides throw with a constant message (through `device_throw`), which GPU
    # compilers can compile, unlike Base's methods that format a message
    @testset "throw overrides" begin
        # does `method` only construct an `E` from a string literal and throw it, or throw it
        # through `device_throw` with a constant message? this checks the lowered code, which
        # unlike inferred code doesn't depend on the Julia version or on options like
        # `--code-coverage`
        function throws_constant(method::Method, E)
            code = Base.uncompressed_ast(method).code
            # Julia 1.11+ lowers global references to separate statements
            resolve(x) = x isa GlobalRef ? getglobal(x.mod, x.name) :
                         x isa Core.SSAValue && code[x.id] isa GlobalRef ? resolve(code[x.id]) :
                         x
            constructed = false
            for stmt in code
                if stmt === nothing || stmt isa Core.ReturnNode || stmt isa LineNumberNode ||
                   stmt isa GlobalRef || Meta.isexpr(stmt, :meta)
                    continue
                elseif Meta.isexpr(stmt, :call)
                    f, args = resolve(stmt.args[1]), stmt.args[2:end]
                    if f === throw && length(args) == 1 && args[1] isa Core.SSAValue
                        continue
                    elseif f === E && length(args) == 1 && args[1] isa String
                        constructed = true
                    elseif f === GPUToolbox.Overlays.device_throw && length(args) == 2 &&
                           resolve(args[1]) === E && args[2] isa Val
                        constructed = true    # the message is carried in the `Val`'s type
                    else
                        return false    # e.g. formatting a message
                    end
                else
                    return false
                end
            end
            return constructed
        end

        @eval module ThrowTest
            Base.Experimental.@MethodTable(table)
            f(T) = T
            Base.Experimental.@overlay table f(::Type{T}) where {T<:Integer} =
                throw(ArgumentError("constant"))
            Base.Experimental.@overlay table f(::Type{T}) where {T<:AbstractFloat} =
                throw(ArgumentError("formatted $T"))
            Base.Experimental.@overlay table f(::Type{T}) where {T<:Complex} =
                $GPUToolbox.Overlays.@device_throw ArgumentError("constant")
        end
        lookup(table, sig) =
            only(Base._methods_by_ftype(sig, table, -1, Base.get_world_counter())).method
        int = Tuple{typeof(ThrowTest.f), Type{Int}}
        float = Tuple{typeof(ThrowTest.f), Type{Float32}}
        @test throws_constant(lookup(ThrowTest.table, int), ArgumentError)
        @test !throws_constant(lookup(ThrowTest.table, int), OverflowError)
        @test !throws_constant(lookup(ThrowTest.table, float), ArgumentError)
        complex = Tuple{typeof(ThrowTest.f), Type{ComplexF32}}
        @test throws_constant(lookup(ThrowTest.table, complex), ArgumentError)
        @test !throws_constant(lookup(ThrowTest.table, complex), OverflowError)

        table = GPUToolbox.Overlays.throw_overrides
        overrides = Any[]
        if isdefined(Base, :__throw_rational_argerror_typemin)
            push!(overrides, (Base.__throw_rational_argerror_typemin, (Type{Int},),
                              ArgumentError))
        end
        if VERSION < v"1.12-"
            push!(overrides, (Base.__throw_rational_numerator_typemin, (Type{Int},),
                              OverflowError))
        end
        # one override covers Base's methods for every type of base
        for T in (Int, Matrix{Int}, Float32)
            push!(overrides, (Base.throw_domerr_powbysq, (T, Int), DomainError))
        end
        table_methods = Method[]
        Base.visit(m -> push!(table_methods, m), table)
        @test length(table_methods) == length(unique(first, overrides))
        for (f, argtypes, E) in overrides
            sig = Tuple{typeof(f), argtypes...}
            @test throws_constant(lookup(table, sig), E)
            # Base formats the message
            @test !throws_constant(which(f, Tuple{argtypes...}), E)
        end
    end

    # overrides in a table must not shadow one another. When Julia 1.12 or 1.13 loads a
    # package image, it only trusts a kernel's edge to an overlay method if no more specific
    # method of the same table intersects it (the method's `interferences` are empty). Other
    # edges are verified against the global method table, which doesn't have the overlay, so
    # the kernel is dropped from the image and compiled again in every session
    # (JuliaLang/julia#64727).
    hasfield(Method, :interferences) && @testset "overlays don't shadow one another" begin
        Overlays = GPUToolbox.Overlays
        for table in (Overlays.float64_overrides, Overlays.int128_overrides,
                      Overlays.throw_overrides)
            shadowed = Method[]
            Base.visit(table) do m
                I = m.interferences
                any(i -> isassigned(I, i), eachindex(I)) && push!(shadowed, m)
            end
            @test isempty(shadowed)
        end
    end

    # device overrides can be called on the CPU by invoking their method directly, but that
    # requires Julia 1.12. Calls within the overrides then use Base's (host) methods.
    VERSION >= v"1.12" && @testset "device overrides" begin
        function override(f, args...; table=GPUToolbox.Overlays.float64_overrides)
            sig = Tuple{typeof(f), map(typeof, args)...}
            matches = Base._methods_by_ftype(sig, table, -1, Base.get_world_counter())
            invoke(f, only(matches).method, args...)
        end

        @testset "throw_domerr_powbysq" begin
            msg = "Cannot raise an integer to a negative power"
            for x in (2, [1 2; 3 4], 2f0)
                @test_throws DomainError(nothing, msg) override(Base.throw_domerr_powbysq,
                    x, -1; table=GPUToolbox.Overlays.throw_overrides)
            end
        end

        # error in ulps, compared to a more precise result
        ulps(x::T, ref) where {T} = isequal(x, T(ref)) ? zero(T) : abs(x - T(ref)) / eps(T(ref))

        @testset "comparisons" begin
            xs = Float32[0, -0.0, 1, -1, 2^24, 2^24 + 2, 2^31, -2^31, 2^32, NaN, Inf, -Inf, 0.5]
            ys = Any[Int32(0), Int32(1), Int32(-1), Int32(2^24 + 1), typemax(Int32),
                     typemin(Int32), UInt32(2^24 + 1), typemax(UInt32)]
            for op in (==, <, <=), x in xs, y in ys
                @test override(op, x, y) == op(x, y)
                @test override(op, y, x) == op(y, x)
            end
            for op in (==, <, <=), x in Float16[0, 1, 2048, 65504, Inf, NaN],
                y in (Int32(2049), typemax(Int64), UInt64(1))
                @test override(op, x, y) == op(x, y)
                @test override(op, y, x) == op(y, x)
            end
        end

        # matches Base for finite quotients with eps(x/y) <= 1, and for special values
        v"1.12-" <= VERSION < v"1.14-" && @testset "div" begin
            xs = Float32[1, 6, 3, -1, 1f7, 7, -7, 0.5, -0.5, 0, -0.0, Inf, -Inf, NaN]
            ys = Float32[0.1, 0.1, 0.3, 0.1, 3, 2, -2, 1, 1, 1, -1, 1, 0, Inf, -Inf, NaN]
            for x in [xs; 5f0; -5f0; 2.5f0; -1.5f0; floatmax(Float32); -floatmax(Float32)], y in [ys; 2f0], r in (RoundToZero, RoundDown, RoundUp,
                RoundNearest, RoundFromZero, RoundNearestTiesAway, RoundNearestTiesUp)
                @test isequal(override(div, x, y, r), div(x, y, r))
            end
        end

        @testset "integer powers" begin
            for x in (0.7f0, -1.3f0, 2f0, -0f0, 1.000001f0), n in (-7, -2, -1, 0, 1, 2, 3, 5, 12, 16777217)
                @test ulps(override(^, x, n), big(x)^n) <= 2
            end
            @test override(^, -1f0, 16777217) == -1
            @test override(^, -1f0, Int32(16777216)) == 1
            @test override(^, -0f0, -16777217) == -Inf
            @test override(^, 0.5f0, typemax(Int64)) == 0
        end

        @testset "hypot" begin
            @test override(Base.Math._hypot, 3f0, 4f0) == 5
            @test override(Base.Math._hypot, 3f30, 4f30) == 5f30
            @test override(Base.Math._hypot, 3f-30, 4f-30) ≈ 5f-30
        end

        # the kernels used by `sind` and friends, on the converted argument
        @testset "degree trigonometry" begin
            if VERSION >= v"1.15.0-DEV.482"
                # the kernels on the reduced argument, which is |x|; includes zeros of sind
                # and cosd, whose signs have to match Base's
                for x in (0f0, 0.001f0, 1f0, 30f0, 44.99f0, 45f0, 90f0, 135f0, 180f0, 269f0,
                          270f0, 359.9f0, 360f0, 1f10, floatmax(Float32))
                    s, c = override(Base.Math.sincos16_kernel,
                                    override(Base.Math.rem_deg16, x)...)
                    @test ulps(s, sind(big(x))) <= 1
                    @test ulps(c, cosd(big(x))) <= 1
                    ref = Base.Math.sincos16_kernel(Base.Math.rem_deg16(x)...)
                    @test signbit.((s, c)) == signbit.(ref)
                end
            else
                for x in (0.001f0, 1f0, 30f0, 44.99f0, -45f0)
                    y = override(Base.Math.deg2rad_ext, x)
                    @test ulps(override(Base.Math.sin_kernel, y), sind(big(x))) <= 1
                    @test ulps(override(Base.Math.cos_kernel, y), cosd(big(x))) <= 1
                end
            end
        end

        @test override(sincospi, 0.25f0) == (sinpi(0.25f0), cospi(0.25f0))

        @testset "rem2pi" begin
            # includes the Float32 values closest to a multiple of 2π, and values around each
            # threshold
            xs = Float32[0, -0.0, 1f-40, -1f-40, 1f-30, -1f-30, 0.1, -0.1, 0.99999994, -0.99999994,
                         1, -1, 3.1415925, -3.1415925, 3.1415927, -3.1415927, 6.283185, -6.283185,
                         6.2831855, -6.2831855, 7, -7, 12.566371, -12.566371, 1f6, -1f6, 1f20,
                         3.0916716f29, -3.0916716f29, 8.799754f10, -8.799754f10, 1011.59283,
                         -1011.59283, floatmax(Float32), -floatmax(Float32),
                         NaN, Inf, -Inf]
            for r in (RoundDown, RoundUp, RoundToZero, RoundNearest), x in xs
                @test ulps(override(rem2pi, x, r), rem2pi(Float64(x), r)) <= 1
            end
            @test override(rem2pi, -0f0, RoundDown) === -0f0
            @test override(rem2pi, 1f-40, RoundToZero) === 1f-40
        end

        @testset "complex division" begin
            zs = ComplexF32[1 + 2im, -3f20 + 1f-20im, 2f38 + 2f38im, 1f-30 - 3f-30im, 1f-20 + 1im,
                            0x1p64, complex(0x1p-64, 0x1p-64), 1f-10]
            for a in zs, b in zs
                @test override(/, a, b) ≈ ComplexF32(ComplexF64(a) / ComplexF64(b))
            end
            for b in zs
                @test override(inv, b) ≈ ComplexF32(inv(ComplexF64(b)))
            end
            @test override(/, 2f38 + 2f38im, 2f38 + 2f38im) == 1
            # normal components shouldn't be lost when subnormals are flushed to zero
            ftz = get_zero_subnormals()
            if set_zero_subnormals(true)
                try
                    @test override(/, 1f20 + 1f-20im, 1f-10 + 0im) ≈ 1f30 + 1f-10im
                finally
                    set_zero_subnormals(ftz)
                end
            end
            @test isequal(override(inv, complex(Inf32, 1f0)), inv(complex(Inf32, 1f0)))
            @test isequal(override(inv, complex(1f0, -0f0)), inv(complex(1f0, -0f0)))
            @test isequal(override(/, 1f0 + 1f0im, complex(1f0, -Inf32)), (1f0 + 1f0im) / complex(1f0, -Inf32))
            @test all(isnan, reim(override(inv, 0f0im)))
            @test all(isnan, reim(override(/, 1f0 + 0im, 0f0im)))

            # zero components have the same signs as Base's, which matters for branch cuts
            vals = Float32[0, -0.0, 1, -1, 2, -2, 0.5, 3, -3]
            exact(x, y) = all(((u, v),) -> iszero(v) || isinteger(v) ? isequal(u, v) : u ≈ v,
                              zip(reim(x), reim(y)))
            @test all(exact(override(/, complex(a, b), complex(c, d)), complex(a, b) / complex(c, d))
                      for a in vals, b in vals, c in vals, d in vals if !iszero(c) || !iszero(d))
            @test all(exact(override(inv, complex(c, d)), inv(complex(c, d)))
                      for c in vals, d in vals if !iszero(c) || !iszero(d))
            @test isequal(override(/, 1f0 + 0im, complex(-1f0, -0f0)), complex(-1f0, 0f0))

            # a normal component shouldn't be lost when intermediate ratios underflow
            q = override(/, complex(1f38, 0f0), complex(1f20, 1f-30))
            @test real(q) ≈ 1f18 && imag(q) ≈ -1f-32

            # normwise accuracy over the whole range
            rnd() = Float32(randn() * 10.0^rand(-37:37))
            for _ in 1:10_000
                a, b = complex(rnd(), rnd()), complex(rnd(), rnd())
                ref = ComplexF64(a) / ComplexF64(b)
                floatmin(Float32) <= abs(ref) <= floatmax(Float32) / 4 || continue
                @test abs(ComplexF64(override(/, a, b)) - ref) <= 2eps(Float32) * abs(ref)
            end
        end

        @testset "rational comparisons" begin
            int128(f, args...) = override(f, args...; table=GPUToolbox.Overlays.int128_overrides)
            ints = Any[0, 1, -1, 3, -7, typemax(Int64), typemin(Int64), typemax(Int64) - 1,
                       2^32, 2^32 + 1, -2^32, typemax(UInt64), UInt64(2)^63, Int32(-5),
                       typemax(Int32), typemin(Int32), UInt32(7), Int8(-128)]
            dens = Any[1, 2, 3, typemax(Int64), 2^32 + 1, typemax(UInt64), UInt64(2)^63,
                       Int32(3), typemax(Int32), UInt8(255)]
            rats = Any[]
            for n in ints, d in dens
                n isa Signed && d isa Unsigned && n < 0 && continue
                q = try
                    n // d
                catch err
                    err isa InexactError || err isa OverflowError || rethrow()
                    continue
                end
                q isa Rational{<:Base.BitInteger64} && push!(rats, q)
            end
            for op in (<, <=)
                for x in rats, y in rats
                    @test int128(op, x, y) == op(x, y)
                end
                for x in rats, y in ints
                    @test int128(op, x, y) == op(x, y)
                    @test int128(op, y, x) == op(y, x)
                end
            end
            floats = Any[0f0, -0f0, 1f0, -1f0, 0.5f0, -1.5f0, 3f0, 2f0^31, 2f0^63, 2f0^64,
                         -2f0^63, floatmax(Float32), nextfloat(0f0), Inf32, -Inf32, NaN32,
                         Float16(1.5), Float16(-65504), 1.5, 2.0^100, -2.0^-1074, NaN]
            for op in (<, <=, cmp), x in rats, y in floats
                @test int128(op, x, y) == op(x, y)
                @test int128(op, y, x) == op(y, x)
            end
            rnd(T) = rand(T) >> rand(0:8sizeof(T)-1)
            for _ in 1:10_000
                x, y = rnd(Int64) // max(rnd(Int64), 1), rnd(Int64) // max(rnd(Int64), 1)
                n = rnd(UInt64)
                @test int128(<, x, y) == (x < y)
                @test int128(<=, x, n) == (x <= n)
                @test int128(<, Float32(y), x) == (Float32(y) < x)
            end
            # fractions that are close to floating-point numbers
            for (n, d) in ((1, 3), (typemax(Int64), typemax(Int64) - 1),
                           (2^53 + 1, 2^53), (-2^24 - 1, 2^24)),
                x in (Float32(n / d), prevfloat(Float32(n / d)), nextfloat(Float32(n / d)),
                      n / d, prevfloat(n / d), nextfloat(n / d)), op in (<, <=, cmp)
                @test int128(op, n // d, x) == op(n // d, x)
                @test int128(op, x, n // d) == op(x, n // d)
            end
        end
    end

    include("synchronization.jl")
    include("launch.jl")
    include("callback.jl")
    include("public.jl")
end
