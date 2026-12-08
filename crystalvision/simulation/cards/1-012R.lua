-- Zack: If you control [Card Name (Aerith)], Zack gains +2000 power. / When
-- Zack enters the field, choose 1 Forward opponent controls. Deal it 2000
-- damage.
return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Aerith" } },
    on_enter = function(ctx)
        local target = ctx:choose_opponent_forward()
        if target then target:deal_damage(2000) end
    end,
}
