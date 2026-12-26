-- Arithmetician (4-032C): When Arithmetician enters the field, select 1
-- number. Dull and Freeze all the Forwards of that cost.
return {
    on_enter = function(ctx)
        local number = ctx:select_number()
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", cost = { number } })) do
            forward:dull()
            forward:freeze()
        end
    end,
}
