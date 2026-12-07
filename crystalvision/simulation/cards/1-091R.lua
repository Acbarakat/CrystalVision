-- Amodar: EX BURST When Amodar enters the field, you may search for 1
-- [Card Name (Lightning)] or [Card Name (Snow)] and add it to your hand.
-- The script layer exposes no name-choice API, so Lightning is preferred
-- and Snow is the fallback when Lightning is absent.
local function search(ctx)
    if not ctx:search_card_name("Lightning") then
        ctx:search_card_name("Snow")
    end
end

return {
    on_enter = search,
    on_ex_burst = search,
}
