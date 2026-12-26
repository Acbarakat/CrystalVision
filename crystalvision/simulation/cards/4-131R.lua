-- Tonbetty (4-131R): EX BURST When Tonbetty enters the field, you may search
-- for 1 [Card Name (Mira)] or [Card Name (Tonberries)] and add it to your
-- hand.
local function find(ctx)
    if ctx:may() then ctx:search_card_names({ "Mira", "Tonberries" }) end
end

return {
    on_enter = find,
    on_ex_burst = find,
}
