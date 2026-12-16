module armkit_worker
    use, intrinsic :: iso_c_binding, only: c_int, c_int32_t, c_int64_t, c_ptr
    implicit none
    private
    public :: armkit_run_worker, armkit_run_range

    interface
        function armkit_run_range(inputs, outputs, strides, workspace, first, last) &
                bind(C, name="armkit_run_range") result(status)
            import :: c_int, c_int64_t, c_ptr
            type(c_ptr), intent(in) :: inputs(*), outputs(*)
            integer(c_int64_t), intent(in) :: strides(*)
            type(c_ptr), value :: workspace
            integer(c_int64_t), value :: first, last
            integer(c_int) :: status
        end function
        function armkit_run_worker(inputs, outputs, strides, workspace, lane, workers) &
                bind(C, name="armkit_run_worker") result(status)
            import :: c_int, c_int32_t, c_int64_t, c_ptr
            type(c_ptr), intent(in) :: inputs(*), outputs(*)
            integer(c_int64_t), intent(in) :: strides(*)
            type(c_ptr), value :: workspace
            integer(c_int32_t), value :: lane, workers
            integer(c_int) :: status
        end function
    end interface
end module armkit_worker
