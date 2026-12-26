-- Kolka (7-069C): When Kolka enters the field, you may search for 1 Earth
-- Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", element = "Earth" })
        if card then ctx:add_to_hand(card) end
    end,
}
