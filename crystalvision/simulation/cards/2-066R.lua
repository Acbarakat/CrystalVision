-- Balthier: When Balthier enters the field, you may search for 1
-- [Card Name (Fran)] and add it to your hand.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_name("Fran") end
    end,
}
