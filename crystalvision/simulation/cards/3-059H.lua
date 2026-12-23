-- King Tycoon (3-059H): EX BURST When King Tycoon enters the field, you may
-- search for 1 [Card Name (Faris)] or 1 [Card Name (Lenna)] and add it to
-- your hand.
local function search_daughters(ctx)
    if ctx:may() then ctx:search_card_names({ "Faris", "Lenna" }) end
end
return { on_enter = search_daughters, on_ex_burst = search_daughters }
