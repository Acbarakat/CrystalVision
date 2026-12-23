-- Faris (3-019H): EX BURST When Faris enters the field, you may search for 1
-- [Card Name (Syldra)] and add it to your hand.
-- If you control [Card Name (Lenna)], Faris gains +1000 power.
local function search_syldra(ctx)
    if ctx:may() then ctx:search_card_name("Syldra") end
end
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Lenna" } },
    on_enter = search_syldra,
    on_ex_burst = search_syldra,
}
