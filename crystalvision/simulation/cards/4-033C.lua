-- Shiva (4-033C, Summon): EX BURST Choose 1 dull Forward. Deal it 6000 damage
-- and 1000 more damage for each [Card Name (Shiva)] in your Break Zone.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", dull = true })
        if not target then return end
        local copies = ctx:count({ zone = "break_zone", scope = "mine", name = "Shiva" })
        target:deal_damage(6000 + 1000 * copies)
    end,
}
