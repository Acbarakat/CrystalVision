-- Paine: EX BURST When Paine enters the field, you may search for 1
-- [Card Name (Yuna)] or 1 [Card Name (Rikku)] and add it to your hand.
local function search(ctx)
    if ctx:may() then ctx:search_card_names({ "Yuna", "Rikku" }) end
end
return { on_enter = search, on_ex_burst = search }
