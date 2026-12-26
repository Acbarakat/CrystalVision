-- Aldo (10-086C): When Aldo enters the field, you may search for 1 Lightning
-- Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", element = "Lightning" })
        if card then ctx:add_to_hand(card) end
    end,
}
