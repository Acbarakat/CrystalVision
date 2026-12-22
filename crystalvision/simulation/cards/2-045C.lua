-- Moomba (Summon): EX BURST Choose 1 Forward. Deal it damage equal to its
-- power minus 1000.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then target:deal_damage(target:power() - 1000) end
    end,
}
