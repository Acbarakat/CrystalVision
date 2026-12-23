-- Emperor Xande: You can only pay with Fire CP to play Emperor Xande onto the
-- field. When Emperor Xande attacks, choose 1 Forward opponent controls. Deal
-- it 5000 damage. When Emperor Xande is put from the field into the Break
-- Zone, choose 1 Forward opponent controls. Deal it 9000 damage.
local OPPONENT_FORWARD = { kind = "Forward", scope = "opponent" }

return {
    pay_only_element = "Fire",
    on_attack = function(ctx)
        local target = ctx:choose_target(OPPONENT_FORWARD)
        if target then target:deal_damage(5000) end
    end,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        local target = ctx:choose_target(OPPONENT_FORWARD)
        if target then target:deal_damage(9000) end
    end,
}
