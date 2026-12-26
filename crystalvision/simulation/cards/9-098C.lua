-- Reeve (9-098C): EX BURST When Reeve enters the field, you may search for 1
-- [Card Name (Vincent)] or [Card Name (Cait Sith)] and add it to your hand.
local function find(ctx)
    if ctx:may() then ctx:search_card_names({ "Vincent", "Cait Sith" }) end
end
return { on_enter = find, on_ex_burst = find }
