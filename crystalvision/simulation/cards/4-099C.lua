-- Usher (4-099C): EX BURST When Usher enters the field, you may search for 1
-- [Card Name (DGS Trooper 1st Class)] or [Card Name (Deepground Soldier)] and
-- add it to your hand.
local function find(ctx)
    if ctx:may() then ctx:search_card_names({ "DGS Trooper 1st Class", "Deepground Soldier" }) end
end

return {
    on_enter = find,
    on_ex_burst = find,
}
