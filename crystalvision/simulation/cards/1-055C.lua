-- Dark Knight (Ice, 1-055C): when put from the field into the Break Zone
-- (broken or not), it deals its controller 1 point of damage.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        ctx:damage_controller(1)
    end,
}
