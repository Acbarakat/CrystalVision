-- A-Ruhn-Senna (4-050R): When A-Ruhn-Senna enters the field, you may search
-- for 1 [Card Name (Kan-E-Senna)] or [Card Name (Raya-O-Senna)] and add it to
-- your hand.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_names({ "Kan-E-Senna", "Raya-O-Senna" }) end
    end,
}
