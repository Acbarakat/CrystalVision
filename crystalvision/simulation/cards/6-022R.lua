-- Ysayle (6-022R): When Ysayle enters the field, you may search for 1 Ice
-- Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", element = "Ice" })
        if card then ctx:add_to_hand(card) end
    end,
}
