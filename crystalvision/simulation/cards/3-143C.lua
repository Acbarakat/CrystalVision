-- Leonora (3-143C): EX BURST When Leonora enters the field, you may search
-- for 1 [Card Name (Palom)] or [Card Name (Porom)] and add it to your hand.
local function search_twins(ctx)
    if ctx:may() then ctx:search_card_names({ "Palom", "Porom" }) end
end
return { on_enter = search_twins, on_ex_burst = search_twins }
