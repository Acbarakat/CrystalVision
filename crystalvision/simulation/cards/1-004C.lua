-- Ifrit: its Summon effect is also its EX Burst effect.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then target:deal_damage(4000) end
    end,
}
