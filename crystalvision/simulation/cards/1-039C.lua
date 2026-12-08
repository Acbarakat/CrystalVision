-- Shiva (Summon): EX BURST Choose 1 dull Forward. Deal it 5000 damage.
return {
    on_play = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", dull = true })
        if target then target:deal_damage(5000) end
    end,
}
