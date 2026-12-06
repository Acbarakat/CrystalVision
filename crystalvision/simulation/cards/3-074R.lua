-- Atomos (Summon): choose 1 Forward. Deal it damage equal to the highest
-- power Forward you control.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if not target then return end

        local highest = ctx:highest_own_forward_power()
        if highest > 0 then target:deal_damage(highest) end
    end,
}
