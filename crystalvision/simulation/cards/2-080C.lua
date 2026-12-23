-- Carbuncle: Choose 1 Summon targeting a Character you control. Cancel its
-- effect.
return {
    on_play = function(ctx)
        ctx:cancel_summon_targeting_mine()
    end,
}
