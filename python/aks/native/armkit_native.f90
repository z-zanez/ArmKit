module armkit_native
    use, intrinsic :: iso_c_binding
    implicit none
    private
    public :: armkit_buffer, armkit_contract, armkit_result, armkit_extent

    type, bind(C) :: armkit_buffer
        type(c_ptr) :: storage
        integer(c_int64_t) :: storage_bytes, byte_offset
        integer(c_int32_t) :: dtype, rank
        type(c_ptr) :: shape, strides
        integer(c_int32_t) :: writable
    end type
    type, bind(C) :: armkit_contract
        integer(c_int32_t) :: abi, inputs, outputs, workers
        integer(c_int64_t) :: workspace_bytes
    end type
    type, bind(C) :: armkit_result
        integer(c_int64_t) :: completed, failed_task
        integer(c_int32_t) :: task_status
    end type
    type, bind(C) :: armkit_extent
        integer(c_int64_t) :: count
        integer(c_int32_t) :: slots
    end type
    public :: aks_native_contract
    public :: aks_native_open
    public :: aks_native_open_host
    public :: aks_native_host_worker_check
    public :: aks_native_prepare
    public :: aks_native_replay
    public :: aks_native_host_phases
    public :: aks_native_host_extent
    public :: aks_native_host_run_range
    public :: aks_native_release
    public :: aks_native_close
    public :: aks_source_grid_contract
    public :: aks_source_grid_open
    public :: aks_source_grid_open_host
    public :: aks_source_grid_host_worker_check
    public :: aks_source_grid_prepare
    public :: aks_source_grid_replay
    public :: aks_source_grid_host_phases
    public :: aks_source_grid_host_extent
    public :: aks_source_grid_host_run_range
    public :: aks_source_grid_release
    public :: aks_source_grid_close

    interface
        function aks_native_contract(contract) &
                bind(C, name="aks_native_contract") result(status)
            import
            integer(c_int) :: status
            type(armkit_contract) :: contract
        end function

        function aks_native_open(root, cpus, count, handle, error, capacity) &
                bind(C, name="aks_native_open") result(status)
            import
            integer(c_int) :: status
            character(kind=c_char) :: root(*), error(*)
            integer(c_int32_t) :: cpus(*)
            integer(c_int32_t), value :: count
            type(c_ptr) :: handle
            integer(c_size_t), value :: capacity
        end function

        function aks_native_open_host(root, handle, error, capacity) &
                bind(C, name="aks_native_open_host") result(status)
            import
            integer(c_int) :: status
            character(kind=c_char) :: root(*), error(*)
            type(c_ptr) :: handle
            integer(c_size_t), value :: capacity
        end function

        function aks_native_host_worker_check(handle, error, capacity) &
                bind(C, name="aks_native_host_worker_check") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: handle
            character(kind=c_char) :: error(*)
            integer(c_size_t), value :: capacity
        end function

        function aks_native_prepare(handle, inputs, ni, outputs, no, workspace, bytes, call, error, capacity) &
                bind(C, name="aks_native_prepare") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: handle, workspace
            type(armkit_buffer) :: inputs(*), outputs(*)
            integer(c_int32_t), value :: ni, no
            integer(c_int64_t), value :: bytes
            type(c_ptr) :: call
            character(kind=c_char) :: error(*)
            integer(c_size_t), value :: capacity
        end function

        function aks_native_replay(call, result, error, capacity) &
                bind(C, name="aks_native_replay") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            type(armkit_result) :: result
            character(kind=c_char) :: error(*)
            integer(c_size_t), value :: capacity
        end function

        function aks_native_host_phases(call, phases) &
                bind(C, name="aks_native_host_phases") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            integer(c_int32_t) :: phases
        end function

        function aks_native_host_extent(call, phase, extent) &
                bind(C, name="aks_native_host_extent") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            integer(c_int32_t), value :: phase
            type(armkit_extent) :: extent
        end function

        function aks_native_host_run_range(call, phase, slot, first, last, result) &
                bind(C, name="aks_native_host_run_range") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            integer(c_int32_t), value :: phase, slot
            integer(c_int64_t), value :: first, last
            type(armkit_result) :: result
        end function

        function aks_native_release(call) &
                bind(C, name="aks_native_release") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
        end function

        function aks_native_close(handle) &
                bind(C, name="aks_native_close") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: handle
        end function

        function aks_source_grid_contract(contract) &
                bind(C, name="aks_source_grid_contract") result(status)
            import
            integer(c_int) :: status
            type(armkit_contract) :: contract
        end function

        function aks_source_grid_open(root, cpus, count, handle, error, capacity) &
                bind(C, name="aks_source_grid_open") result(status)
            import
            integer(c_int) :: status
            character(kind=c_char) :: root(*), error(*)
            integer(c_int32_t) :: cpus(*)
            integer(c_int32_t), value :: count
            type(c_ptr) :: handle
            integer(c_size_t), value :: capacity
        end function

        function aks_source_grid_open_host(root, handle, error, capacity) &
                bind(C, name="aks_source_grid_open_host") result(status)
            import
            integer(c_int) :: status
            character(kind=c_char) :: root(*), error(*)
            type(c_ptr) :: handle
            integer(c_size_t), value :: capacity
        end function

        function aks_source_grid_host_worker_check(handle, error, capacity) &
                bind(C, name="aks_source_grid_host_worker_check") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: handle
            character(kind=c_char) :: error(*)
            integer(c_size_t), value :: capacity
        end function

        function aks_source_grid_prepare(handle, inputs, ni, outputs, no, workspace, bytes, call, error, capacity) &
                bind(C, name="aks_source_grid_prepare") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: handle, workspace
            type(armkit_buffer) :: inputs(*), outputs(*)
            integer(c_int32_t), value :: ni, no
            integer(c_int64_t), value :: bytes
            type(c_ptr) :: call
            character(kind=c_char) :: error(*)
            integer(c_size_t), value :: capacity
        end function

        function aks_source_grid_replay(call, result, error, capacity) &
                bind(C, name="aks_source_grid_replay") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            type(armkit_result) :: result
            character(kind=c_char) :: error(*)
            integer(c_size_t), value :: capacity
        end function

        function aks_source_grid_host_phases(call, phases) &
                bind(C, name="aks_source_grid_host_phases") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            integer(c_int32_t) :: phases
        end function

        function aks_source_grid_host_extent(call, phase, extent) &
                bind(C, name="aks_source_grid_host_extent") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            integer(c_int32_t), value :: phase
            type(armkit_extent) :: extent
        end function

        function aks_source_grid_host_run_range(call, phase, slot, first, last, result) &
                bind(C, name="aks_source_grid_host_run_range") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
            integer(c_int32_t), value :: phase, slot
            integer(c_int64_t), value :: first, last
            type(armkit_result) :: result
        end function

        function aks_source_grid_release(call) &
                bind(C, name="aks_source_grid_release") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: call
        end function

        function aks_source_grid_close(handle) &
                bind(C, name="aks_source_grid_close") result(status)
            import
            integer(c_int) :: status
            type(c_ptr), value :: handle
        end function
    end interface
end module armkit_native
