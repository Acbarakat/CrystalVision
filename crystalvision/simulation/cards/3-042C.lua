-- Deepground Soldier (3-042C): When Deepground Soldier enters the field, you
-- may search for 1 [Card Name (Deepground Soldier)] of cost 3 and add it to
-- your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ name = "Deepground Soldier", cost = { 3 } })
        if card then ctx:add_to_hand(card) end
    end,
}
