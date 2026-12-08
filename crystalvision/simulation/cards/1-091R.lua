-- Amodar: EX BURST When Amodar enters the field, you may search for 1
-- [Card Name (Lightning)] or [Card Name (Snow)] and add it to your hand.
local function search(ctx)
    if ctx:may() then ctx:search_card_names({ "Lightning", "Snow" }) end
end

return {
    on_enter = search,
    on_ex_burst = search,
}
