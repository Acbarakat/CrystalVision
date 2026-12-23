-- Rydia (3-096R): When Rydia enters the field, you may search for 1 Summon
-- and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Summon" })
        if card then ctx:add_to_hand(card) end
    end,
}
