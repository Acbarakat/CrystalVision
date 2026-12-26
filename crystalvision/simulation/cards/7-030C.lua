-- Goblin (7-030C): Put Goblin into the Break Zone: Search for 1 Monster and
-- add it to your hand.
-- Discard Goblin: Choose 1 dull Forward. Deal it 3000 damage. You can only use
-- this ability if Goblin is in your hand.
-- BLOCKED (not scripted): "Discard Goblin: ... You can only use this ability if
-- Goblin is in your hand." (needs activated abilities usable from the hand)
return {
    activated = {
        discard_source = true,
        on_resolve = function(ctx)
            local card = ctx:search({ kind = "Monster" })
            if card then ctx:add_to_hand(card) end
        end,
    },
}
