-- Mystic Knight (3-116C): When Mystic Knight is put from the field into the
-- Break Zone, choose 1 Forward opponent controls. Deal it 4000 damage.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(4000) end
    end,
}
