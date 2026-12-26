-- Phoinix (20-018H): When Phoinix enters the field, choose 1 Forward. Deal it
-- 9000 damage.
-- Remove 4 cards in the Break Zone from the game: Until the end of the turn,
-- Phoinix also becomes a Forward with 9000 power. You can only use this
-- ability once per turn.
-- BLOCKED (not scripted): "Remove 4 cards in the Break Zone from the game:
-- ... Phoinix also becomes a Forward" (needs a remove-from-Break-Zone cost)
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then target:deal_damage(9000) end
    end,
}
