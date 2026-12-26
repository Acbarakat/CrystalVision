-- Dycedarg (4-105R): When Dycedarg is put from the field into the Break Zone,
-- choose 1 active Forward opponent controls. Deal it 7000 damage.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent", dull = false })
        if target then target:deal_damage(7000) end
    end,
}
