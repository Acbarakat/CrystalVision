-- Adrammelech, the Wroth (Summon): EX BURST Choose 1 active Forward. Deal it
-- 7000 damage.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", dull = false })
        if target then target:deal_damage(7000) end
    end,
}
