-- Agrias: First Strike; entry searches Ovelia.
return { keywords = { "First Strike" }, on_enter = function(ctx) if ctx:may() then ctx:search_card_name("Ovelia") end end,
    on_ex_burst = function(ctx) if ctx:may() then ctx:search_card_name("Ovelia") end end }
