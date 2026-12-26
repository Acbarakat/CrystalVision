-- Mewt (4-044R): EX BURST When Mewt enters the field, you may search for 1
-- [Card Name (Cid Randell)] or [Card Name (Remedi)] and add it to your hand.
local function find(ctx)
    if ctx:may() then ctx:search_card_names({ "Cid Randell", "Remedi" }) end
end

return {
    on_enter = find,
    on_ex_burst = find,
}
