-- Alphinaud (12-004R): When Alphinaud enters the field due to your Summons or
-- abilities, you may search for 1 Character and add it to your hand.
-- BLOCKED (not scripted): the same trigger when an ability plays Alphinaud from
-- the hand (the entry does not record whether it was cast or played by an
-- effect; an entry from any other zone is always an effect)
return {
    on_enter = function(ctx)
        if ctx:entered_from() == "hand" or not ctx:may() then return end
        local card = ctx:search({ kind = "Character" })
        if card then ctx:add_to_hand(card) end
    end,
}
