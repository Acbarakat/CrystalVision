-- Merlwyb (4-138R): When Merlwyb enters the field, you may search for 1 Water
-- Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", element = "Water" })
        if card then ctx:add_to_hand(card) end
    end,
}
