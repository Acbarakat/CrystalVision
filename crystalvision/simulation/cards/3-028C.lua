-- Semblance of a Gunslinger (3-028C): When Semblance of a Gunslinger deals
-- damage to your opponent, choose 1 dull Forward. You may deal it 5000
-- damage.
return {
    on_damage_opponent = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", dull = true })
        if target and ctx:may() then target:deal_damage(5000) end
    end,
}
