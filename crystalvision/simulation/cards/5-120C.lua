-- Louisoix (5-120C): When Louisoix enters the field, you may search for 1
-- [Card Name (Alisaie)] or [Card Name (Alphinaud)] and add it to your hand.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_names({ "Alisaie", "Alphinaud" }) end
    end,
}
