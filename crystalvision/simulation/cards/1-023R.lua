-- Brynhildr (Summon): EX BURST Choose 1 Forward. Deal it 7000 damage.
-- A Summon's EX Burst resolves its complete on_play effect.
return {
    on_play = function(ctx)
        local target = ctx:choose_forward()
        if target then target:deal_damage(7000) end
    end,
}
