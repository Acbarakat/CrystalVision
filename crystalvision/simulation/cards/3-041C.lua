-- Deepground Soldier (3-041C): When Deepground Soldier enters the field, you
-- may search for 1 [Card Name (DGS Trooper 1st Class)] and add it to your
-- hand.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_name("DGS Trooper 1st Class") end
    end,
}
