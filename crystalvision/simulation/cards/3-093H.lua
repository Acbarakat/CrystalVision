-- Brandelis (3-093H): EX BURST When Brandelis enters the field, you may
-- search for 1 [Card Name (Segwarides)] or [Card Name (Pellinore)] and add
-- it to your hand.
-- For each [Card Name (Segwarides)] and [Card Name (Pellinore)] you control,
-- Brandelis gains +1000 power.
local function search_knights(ctx)
    if ctx:may() then ctx:search_card_names({ "Segwarides", "Pellinore" }) end
end
return {
    power_grants = {
        {
            amount = 1000,
            scale = "count",
            count = { scope = "mine", name = { "Segwarides", "Pellinore" } },
        },
    },
    on_enter = search_knights,
    on_ex_burst = search_knights,
}
